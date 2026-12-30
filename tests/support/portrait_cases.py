"""Shared deterministic inputs for the RealVis freeze and isolated golden process.

Keep this module limited to stdlib and core imports: the golden child executes
its source after installing the core-only import guard.
"""

from datetime import date

from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.records import Personality, is_first_team_manager
from kitshot.core.settings_values import MAN, WOMAN
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    HAIR_FAMILIES,
    clothes_families,
    pick_backdrop,
    shoot_for,
)
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import pick_pose, sample_sheet
from kitshot.core.wardrobe import media_pose, outfit_for


def portrait_cases(models):
    HOME = Kit(("red", "white"), "stripes", shorts="black", trim="white")
    KEEPER = Kit(("green",), shorts="green", gloves="black", goalkeeper=True)
    GAME_DATE = date(2027, 1, 15)
    PERSONALITY = Personality(14, 18, 6, 12, 19, 9, 4, 15)
    # role: (unique ID, age, wording, staff job, media role)
    ROLES = {
        "player": (2002064401, 17, "W02", None, None),
        "goalkeeper": (2002064402, 24, "W06", None, None),
        "manager": (2002064403, 52, "W10", "Manager", None),
        "coach": (2002064404, 44, "W09", "First Team Coach", None),
        "journalist": (2002064405, 35, "W08", None, "journalist"),
        "press officer": (2002064406, 40, "W08", None, "press officer"),
    }

    for model in models:
        for gender in (WOMAN, MAN):
            for role, (uid, age, wording, job, media) in ROLES.items():
                for version, framing in ((1, "face"), (8, "varied")):
                    for fm in (False, True):
                        hair, skin = (11, 12) if fm else (None, None)
                        personality = PERSONALITY if fm else None
                        sheet = sample_sheet(
                            "golden-career",
                            uid,
                            version,
                            height_cm=183,
                            strength=13,
                            personality=personality,
                            manager=is_first_team_manager(job),
                            fm_hair_colour=hair,
                            fm_skin_tone=skin,
                        )
                        man = None
                        if gender == MAN:
                            man = sample_man_sheet(
                                "golden-career",
                                uid,
                                version,
                                nation=5 if fm else None,
                                personality=personality,
                                fm_hair_colour=hair,
                                fm_skin_tone=skin,
                            )
                        if job or media:
                            wear = outfit_for(HOME, media or job, age, sheet.base_seed, version)
                            if media or is_first_team_manager(job):
                                pose = media_pose(wear, sheet.base_seed, version)
                            else:
                                pose = pick_pose(sheet.base_seed, version)
                            backdrop = DEFAULT_BACKDROP
                            if framing == "varied":
                                avoid = clothes_families(HOME) | HAIR_FAMILIES.get(
                                    sheet.hair_colour, frozenset()
                                )
                                backdrop = pick_backdrop(sheet.base_seed, version, avoid)
                        else:
                            kit = KEEPER if role == "goalkeeper" else HOME
                            shoot = shoot_for(
                                kit,
                                shoot_hair(sheet, man, age),
                                sheet.base_seed,
                                version,
                                home=HOME,
                                age=age,
                                game_date=GAME_DATE,
                            )
                            wear, pose, backdrop = shoot.wear, shoot.pose, shoot.backdrop
                        if framing == "face":
                            pose = ""
                        prompt = portrait_prompt(
                            model,
                            gender,
                            sheet=sheet,
                            man=man,
                            wording=wording,
                            age=age,
                            wear=wear,
                            pose=pose,
                            backdrop=backdrop,
                            framing=framing,
                            image_version=version,
                        )
                        yield (
                            [model, gender, role, version, fm],
                            prompt,
                            sheet,
                            man,
                            wear,
                            pose,
                            backdrop,
                        )
