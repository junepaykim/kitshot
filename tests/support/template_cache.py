"""Process-local Jinja code reuse for the Kitshot web tests."""

from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from types import CodeType, FunctionType

from jinja2 import BytecodeCache, Environment, FileSystemLoader, Undefined, select_autoescape
from jinja2.bccache import Bucket
from jinja2.defaults import DEFAULT_FILTERS, DEFAULT_POLICIES, DEFAULT_TESTS

from kitshot.web import presentation

_FILTERS = DEFAULT_FILTERS.copy()
_TESTS = DEFAULT_TESTS.copy()
_POLICIES = deepcopy(DEFAULT_POLICIES)
_LOCAL_DATETIME = presentation._local_datetime
_FACTORY_GLOBALS = presentation.create_templates.__globals__
_FACTORY_FILTER_CODES = tuple(
    const
    for const in presentation.create_templates.__code__.co_consts
    if isinstance(const, CodeType)
)
_AUTOESCAPE_CODE = select_autoescape().__code__


def _compilation_settings(env: Environment, name: str) -> tuple[object, ...] | None:
    # Extensions, custom filters/tests and other compiler hooks can make generated
    # code depend on arbitrary environment state. Use ordinary compilation for them.
    if (
        type(env) is not Environment
        or type(env.loader) is not FileSystemLoader
        or env.extensions
        or env.finalize is not None
        or env.undefined is not Undefined
        or env.sandboxed
        or env.concat is not Environment.concat
        or env.code_generator_class is not Environment.code_generator_class
        or env.policies != _POLICIES
        or env.tests != _TESTS
        or not _FILTERS.items() <= env.filters.items()
    ):
        return None

    custom_filters = []
    for filter_name in sorted(env.filters.keys() - _FILTERS.keys()):
        function = env.filters[filter_name]
        if function is not _LOCAL_DATETIME and not (
            isinstance(function, FunctionType)
            and any(function.__code__ is code for code in _FACTORY_FILTER_CODES)
            and function.__globals__ is _FACTORY_GLOBALS
            and function.__closure__ is None
            and function.__defaults__ is None
            and function.__kwdefaults__ is None
            and not vars(function)
        ):
            return None
        custom_filters.append((filter_name, function.__code__))

    autoescape = env.autoescape
    if isinstance(autoescape, FunctionType) and autoescape.__code__ is _AUTOESCAPE_CODE:
        autoescape = autoescape(name)
    if type(autoescape) is not bool:
        return None

    return (
        autoescape,
        env.is_async,
        env.optimized,
        env.block_start_string,
        env.block_end_string,
        env.variable_start_string,
        env.variable_end_string,
        env.comment_start_string,
        env.comment_end_string,
        env.line_statement_prefix,
        env.line_comment_prefix,
        env.trim_blocks,
        env.lstrip_blocks,
        env.newline_sequence,
        env.keep_trailing_newline,
        tuple(custom_filters),
    )


class _TestBucket(Bucket):
    cache_key: tuple[object, ...] | None


class TemplateCodeCache(BytecodeCache):
    """Bounded LRU of code objects. Jinja still loads sources and binds each template."""

    def __init__(self, max_entries: int = 256) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: OrderedDict[tuple[object, ...], CodeType] = OrderedDict()
        self._lock = Lock()

    def get_bucket(
        self, environment: Environment, name: str, filename: str | None, source: str
    ) -> Bucket:
        key = self.get_cache_key(name, filename)
        checksum = self.get_source_checksum(source)
        bucket = _TestBucket(environment, key, checksum)
        settings = _compilation_settings(environment, name)
        bucket.cache_key = None if settings is None else (name, filename, checksum, settings)
        if bucket.cache_key is not None:
            with self._lock:
                bucket.code = self._entries.get(bucket.cache_key)
                if bucket.code is not None:
                    self._entries.move_to_end(bucket.cache_key)
        return bucket

    def set_bucket(self, bucket: Bucket) -> None:
        assert isinstance(bucket, _TestBucket)
        if bucket.cache_key is not None and bucket.code is not None:
            with self._lock:
                self._entries[bucket.cache_key] = bucket.code
                self._entries.move_to_end(bucket.cache_key)
                if len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
