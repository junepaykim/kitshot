"""Long Studio prompts through preview, job preparation, rendering and persistence."""

import json
from contextlib import closing
from unittest.mock import Mock

import pytest
from factories import MY_CLUB, player, snapshot, staff_member
from fakes import FakeTagger, FakeZImageRenderer

from kitshot.core.job_records import JobFilter
from kitshot.core.manager_studio import PROMPT_LIMIT, StudioSettings
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.core.traits import picture_seed
from kitshot.datasource.kits import load_kits
from kitshot.persistence import club_queries, db, jobs
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline import manager_portrait as manager
from kitshot.pipeline import manual, publish
from kitshot.pipeline.portrait_setup import studio_preview
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker

UID = 4321

APPEARANCE = (
    "차분한 표정의 중년 감독, 자연스러운 검은 머리와 희끗희끗한 관자놀이, "
    "부드럽게 정돈된 눈썹과 진한 갈색 눈동자, 둥근 이마와 곧은 콧등, "
    "편안한 입매와 뚜렷한 턱선, 자연스러운 피부 결과 눈가의 잔주름, "
    "양쪽 귀가 드러나는 단정한 짧은 머리, 은은한 미소와 자신감 있는 시선, "
    "얼굴에 고르게 퍼지는 부드러운 빛, 실제 피부처럼 자연스러운 색감, "
    "이마에 살짝 내려오는 머리카락과 깔끔하게 정리된 구레나룻, "
    "광대뼈를 따라 살짝 드리운 그림자와 또렷한 눈매, "
    "정면을 바라보는 안정적인 자세와 온화한 인상, 짙은 갈색의 작은 안경테"
)
OUTFIT = (
    "짙은 남색의 단정한 스포츠 재킷과 흰색 면 셔츠, 목까지 단추를 채운 옷차림, "
    "은은한 회색 줄무늬가 들어간 넥타이, 깔끔하게 접힌 재킷의 옷깃, "
    "어깨에 자연스럽게 맞는 재킷과 부드러운 울 소재, "
    "소매 끝의 작은 검은 단추와 정교한 봉제선, 차분한 무광택의 원단, "
    "가슴 주머니에는 단순한 흰색 손수건, 단정하게 정리된 셔츠의 목깃, "
    "정갈하게 매듭을 지은 넥타이와 자연스러운 옷 주름, "
    "촘촘히 엮인 짙은 남색 실과 섬세한 바느질, 고르게 맞물린 단추, "
    "은은한 남색 안감과 세밀하게 마감된 가장자리, 옷깃 끝에 작은 녹색 자수"
)


def synthetic_template_ids(text):
    """One synthetic token per code point, plus five chat-template markers."""
    return [1, 2, *map(ord, text), 3, 4, 5]


class LongPromptRenderer(FakeZImageRenderer):
    """The renderer API with a deterministic, untruncated synthetic tokenizer."""

    def prompt_tokens(self, prompt):
        return len(synthetic_template_ids(prompt.positive))


@pytest.mark.parametrize("drafts", [1, 2, 4, 8])
def test_long_korean_studio_drafts_and_later_redraw(config_file, drafts):
    # All state belongs to the temporary test database, with no FM folder configured.
    config = config_file.read_text(encoding="utf-8")
    config_file.write_text(
        config.replace(
            f'fm_user_dir = "{(config_file.parent / "fm").as_posix()}"', 'fm_user_dir = ""'
        ),
        encoding="utf-8",
    )
    path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(path)) as conn:
        settings = set_overrides(
            conn,
            {
                "staff.enabled": False,
                "staff.include_human_manager": False,
                "style.model": "animagine",
                "style.staff_model": "zimage_turbo",
                "style.framing": "face",
                "groups.a.detail_size": "smaller",
                "groups.a.candidates": 2,
            },
            config_file,
        )
        assert settings.paths.fm_user_dir is None
        run_sync(
            conn,
            snapshot([player(1001)], staff=[staff_member(UID, human=True)]),
            settings,
            save_file="career.fm",
        )
        career = jobs.load_career(conn)
        assert career is not None
        assert 200 < len(APPEARANCE) <= PROMPT_LIMIT
        assert 200 < len(OUTFIT) <= PROMPT_LIMIT
        studio = StudioSettings("man", f"  {OUTFIT}  ", f"  {APPEARANCE}  ")
        kits = load_kits(
            data_dir=settings.paths.data_dir, install_dir=settings.paths.fm_install_dir
        )
        preview = studio_preview(
            conn, career, UID, studio, settings, kit=kits.kit_for(MY_CLUB, False)
        )
        assert preview.model_key == "zimage_turbo"
        positive = preview.prompt.positive
        assert APPEARANCE in positive and OUTFIT in positive
        assert "fully clothed" in positive
        assert len(synthetic_template_ids(positive)) > 512
        assert positive.index("작은 녹색 자수") > 512
        assert conn.execute("SELECT COUNT(*) FROM traits").fetchone()[0] == 0
        manager.draw_drafts(conn, career.id, UID, studio, drafts, settings)

        assert club_queries.studio_settings(conn, career.id, UID) == studio
        renderer = LongPromptRenderer()
        renderer.detail = Mock(wraps=renderer.detail)
        tagger = FakeTagger(
            (["boy", "sensitive"] + ["boy"] * max(0, drafts - 2))[:drafts], default="boy"
        )

        def build(key):
            assert key == "zimage_turbo"
            return renderer

        worker = Worker(
            conn,
            settings,
            kits,
            career,
            renderer_factory=build,
            tagger_factory=lambda: tagger,
            fm_check=lambda: False,
        )
        queued = next(item for item in worker.preview(JobFilter()) if item.job.unique_id == UID)
        assert queued.model_key == "zimage_turbo"
        assert queued.job.drafts == drafts
        assert queued.prompt.positive == positive and queued.prompt.negative == ""
        assert queued.shot == preview.setup.shot
        assert queued.shot.crop == "face"
        outcome = worker.run_job(queued.job, publish=False)
        assert outcome.status == "done" and outcome.held == "studio"
        assert renderer.prompts == [queued.prompt] * drafts
        assert renderer.trips == [[queued.prompt]]
        row = conn.execute("SELECT * FROM images WHERE id=?", (outcome.image_id,)).fetchone()
        assert row["model"] == IMAGE_MODELS["zimage_turbo"].repo
        assert row["prompt"] == positive and row["negative_prompt"] == ""
        meta = json.loads(row["render"])
        checks = json.loads(row["check_result"])
        assert meta["appearance_prompt"] == APPEARANCE and meta["outfit_prompt"] == OUTFIT
        assert meta["prompt_tokens"] == len(positive) + 5
        assert "prompt_chunks" not in meta
        assert renderer.texts == {positive, ""}
        assert all(meta["shot"][key] == value for key, value in queued.shot.context().items())
        assert meta["detail"]["used"] and meta["qc_content_enforced"]
        assert checks["passed"]
        seeds = [picture_seed(queued.sheet.base_seed, row["version"], 0, i) for i in range(drafts)]
        assert [candidate["seed"] for candidate in checks["candidates"]] == seeds
        assert [seed for kind, seed in renderer.calls if kind == "render"] == seeds
        assert row["seed"] == checks["chosen"]["seed"]
        assert renderer.detail.call_count == 1
        assert renderer.detail.call_args.args[1:3] == (queued.prompt, row["seed"])
        assert set(renderer.references) == {None}
        assert [candidate["passed"] for candidate in checks["candidates"]] == (
            [True, False] + [True] * max(0, drafts - 2)
        )[:drafts]
        assert not row["is_current"] and row["published_path"] is None

        if drafts > 1:
            with pytest.raises(manual.ManualError) as rejected:
                manager.choose_draft(
                    conn,
                    career.id,
                    career.key,
                    UID,
                    row["id"],
                    0,
                    1,
                    settings,
                    expected_current=None,
                )
            assert rejected.value.code == "candidate_failed"
        assert conn.execute("SELECT COUNT(*) FROM images WHERE is_current").fetchone()[0] == 0
        assert (
            conn.execute("SELECT COUNT(*) FROM images WHERE published_path IS NOT NULL").fetchone()[
                0
            ]
            == 0
        )

        # An accepted selection is committed before the missing-folder publication error.
        with pytest.raises(publish.FolderNotSetError):
            manager.choose_draft(
                conn,
                career.id,
                career.key,
                UID,
                row["id"],
                0,
                checks["chosen"]["index"],
                settings,
                expected_current=None,
            )
        assert conn.execute("SELECT id FROM images WHERE is_current").fetchone()[0] == row["id"]
        manager.unlock(conn, career.id, UID, settings)
        manager.generate(conn, career.id, UID, settings)
        redraw = next(item for item in worker.preview(JobFilter()) if item.job.unique_id == UID)
        assert redraw.job.kind == "redraw" and redraw.job.drafts is None
        assert redraw.prompt == queued.prompt
        assert redraw.shot == queued.shot
        result = worker.run_job(redraw.job, publish=False)
        assert result.status == "done" and not result.held
        saved = conn.execute("SELECT * FROM images WHERE id=?", (result.image_id,)).fetchone()
        assert saved["is_current"] and saved["prompt"] == positive
        assert saved["model"] == row["model"] and saved["negative_prompt"] == ""
        saved_meta = json.loads(saved["render"])
        assert saved_meta["prompt_tokens"] == meta["prompt_tokens"]
        assert saved_meta["appearance_prompt"] == APPEARANCE
        assert saved_meta["outfit_prompt"] == OUTFIT
        assert saved_meta["detail"]["used"] and saved_meta["qc_content_enforced"]
        assert json.loads(saved["check_result"])["passed"]
        assert renderer.prompts[drafts:] == [queued.prompt] * settings.groups.a.candidates
        assert renderer.detail.call_count == 2
        assert renderer.detail.call_args.args[1:3] == (queued.prompt, saved["seed"])
        assert renderer.trips == [[queued.prompt]]
        assert set(renderer.references) == {None}
        assert club_queries.studio_settings(conn, career.id, UID) == studio
        assert not (config_file.parent / "fm").exists()
