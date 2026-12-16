# Compatibility

Games recorded so far. This is a record of observed results, not a
promise: a game reaching gameplay or a menu has not been proven
playable from start to finish, and results can change between builds.

Last updated: 2026-12-16.

## Status meanings

| Status | Meaning |
| --- | --- |
| **In-game** | Gameplay was reached |
| **Menus** | The game runs to its menus; gameplay is not proven yet |
| **Boots, then stops** | The game starts, then stops on a known problem |
| **No frame** | The game does not reach a displayed frame |
| **Install fails** | The game cannot be installed yet |

## Games

| Game | Status | Last evidence | Notes |
| --- | --- | --- | --- |
| Rayman Legends | In-game | 2026-12-14 | Works on the Dynarmic engine; a phone screenshot showed 33 FPS. Complete playability is not proven. |
| BADLAND | In-game | 2026-12-14 | Works after the mask-update fragment program and NP TUS fixes. Complete playability is not proven. |
| LittleBigPlanet PS Vita | In-game | 2026-12-08 | Reached gameplay at about 6 FPS on an older build. Stability is not proven, and it has not been retested on the current Dynarmic build. |
| Dead or Alive 5 Plus | In-game | - | US release. Playable and still buggy. |
| Dead or Alive Xtreme 3: Venus | In-game | - | Asian release. Playable and still buggy. |
| FIFA Soccer 13 | In-game | - | US release. Playable and still buggy. |
| Gravity Rush | In-game | - | US release. Playable and still buggy. |
| Helldivers | In-game | - | US release. Playable and still buggy. |
| Hot Shots Golf: World Invitational | In-game | - | US release. Playable and still buggy. |
| Hustle Kings | In-game | - | US release. Playable and still buggy. |
| Killzone: Mercenary | In-game | - | US release. Playable and still buggy. |
| LIMBO | In-game | - | US release. Playable and still buggy. |
| Madden NFL 13 | In-game | - | US release. Playable and still buggy. |
| MLB 12: The Show | In-game | - | US release. Playable and still buggy. |
| Mortal Kombat | In-game | - | US release. Playable and still buggy. |
| MotorStorm RC | In-game | - | US release. Playable and still buggy. |
| OlliOlli | In-game | - | US release. Playable and still buggy. |
| Persona 4 Golden | In-game | - | US release. Playable and still buggy. |
| Resistance: Burning Skies | In-game | - | US release. Playable and still buggy. |
| Ridge Racer | In-game | - | US release. Playable and still buggy. |
| Tales from Space: Mutant Blobs Attack | In-game | - | US release. Playable and still buggy. |
| Ultimate Marvel vs. Capcom 3 | In-game | - | US release. Playable and still buggy. |
| Virtua Tennis 4 | In-game | - | US release. Playable and still buggy. |
| WipEout 2048 | In-game | - | US release. Playable and still buggy. |
| Zen Pinball 2 | In-game | - | US release. Playable and still buggy. |
| Uncharted: Golden Abyss | Menus | 2026-12-15 | Runs on the Dynarmic engine. The menu measured 8 FPS before the page-table change, compared with 12 FPS on the old engine; the page-table result still needs a combined phone test. Graphics and performance problems remain, and gameplay is not proven. |
| Resident Evil Revelations 2 | Boots, then stops | 2026-12-15 | Boots on the Dynarmic engine, then stops on a write to address 0 with a null thread pointer. Deferred until after the current plan work. |
| Ratchet & Clank: Full Frontal Assault | Boots, then stops | 2026-12-14 | Reached frame 553 or later, then stopped at the unimplemented `sceNpSignalingInit` service. The missing NP signaling and related services are compatibility work, not a per-game fix. |
| Tearaway | No frame | 2026-12-13 | Still does not reach a displayed frame. The touch-input starvation was fixed, but the remaining cause is not proven. |
| Assassin's Creed | Install fails | 2026-12-15 | Installation stops at the PFS sector HMAC integrity check, although the same files work elsewhere. Deferred until after the current plan work. |

## Updating this list

Record the date, the furthest point reached, and any measured frame
rate. Do not mark a game playable unless gameplay was actually
reached, and do not claim a game is completable unless it was played
through.
