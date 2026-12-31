# Item 4 Blind Human Grades Summary (18 Tune Questions, `qfilter_v2` Top-5)

No question text, answer text, or filing text is stored here — counts, IDs, and page numbers only.
Default primary model kept: `gemini-3.1-flash-lite`. Unanswerable tests for `gemini-helium` and `gemini-4-hydrogen`: skipped.

| Model | Correct | Wrong | Unsure | Ungraded | Errors | Refusals | Correct that were Refusals | Correct Missing >=1 Gold Page | Correct Answered w/ All Gold Pages |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini-3.1-flash-lite` | `11` | `3` | `4` | `0` | `0` | `5` | `1` | `3` | `8` |
| `gemini-helium` | `9` | `6` | `3` | `0` | `5` | `4` | `1` | `2` | `7` |
| `gemini-4-hydrogen` | `10` | `3` | `5` | `0` | `1` | `8` | `1` | `2` | `8` |

## `gemini-3.1-flash-lite` Correct Answers — Refusal & Gold-Page Evidence

- Correct total: `11`
- Correct that were refusals: `1`
- Correct missing at least one gold page: `3` (missing all gold pages: `3`)
- Both refusal and missing gold page: `1`
- Answered with all gold pages present: `8`

| Question ID | Refused | Refusal Source | Auto-Correct | Cit Verified | Gold Pages | Missing Gold Pages |
| --- | --- | --- | --- | --- | --- | --- |
| `financebench_id_00206` | `False` | `-` | `False` | `2/2` | `JPMORGAN_2022_10K:p3` | `JPMORGAN_2022_10K:p3` |
| `financebench_id_00407` | `False` | `-` | `False` | `1/1` | `MGMRESORTS_2023Q2_10Q:p11` | `none` |
| `financebench_id_00494` | `False` | `-` | `False` | `1/1` | `BOEING_2022_10K:p9` | `none` |
| `financebench_id_00822` | `True` | `model_refusal` | `False` | `0/0` | `FOOTLOCKER_2022_8K_dated-2022-05-20:p2` | `FOOTLOCKER_2022_8K_dated-2022-05-20:p2` |
| `financebench_id_00839` | `False` | `-` | `True` | `1/1` | `FOOTLOCKER_2022_8K_dated_2022-08-19:p2` | `none` |
| `financebench_id_00995` | `False` | `-` | `True` | `1/1` | `AMD_2022_10K:p4` | `AMD_2022_10K:p4` |
| `financebench_id_01163` | `False` | `-` | `False` | `1/1` | `NIKE_2023_10K:p62` | `none` |
| `financebench_id_01244` | `False` | `-` | `False` | `2/2` | `CVSHEALTH_2022_10K:p68` | `none` |
| `financebench_id_03838` | `False` | `-` | `True` | `1/1` | `BLOCK_2020_10K:p86` | `none` |
| `financebench_id_04171` | `False` | `-` | `True` | `1/1` | `MGMRESORTS_2018_10K:p57` | `none` |
| `financebench_id_07661` | `False` | `-` | `True` | `1/1` | `BLOCK_2020_10K:p90` | `none` |
