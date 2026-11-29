# The scheduler's record, 27 September to 26 October 2026, and the census of collected uploads

These files hold the evidence for the agents' record reported in the paper *Robotic Weed Detection and Applications*
(Section 3.5 and Fig. 1). `count_agent_record.py` recomputes every number below from them.

| File | What it holds |
|---|---|
| `ledger_extract_2026-09-27_2026-10-26.jsonl` | Every executed action, failed step, lane hold and release, automatic pause and resume, stall and source event of the weed scheduler's ledger, from its first line (2026-09-27T11:42:01Z) to 2026-10-26T23:59:59Z, plus the release of the data lane's hold on 2026-10-27. 452 events. |
| `census_uploads.csv` | The 156 public uploads that the collector downloaded with at least one file, 2026-04-16 to 2026-10-07: slug, platform, kind, files (each upload's largest recorded count), annotation, and the reason an upload was off-goal or quarantined. |
| `quarantines_2026-09-30_to_10-07.csv` | The 16 source quarantines the scheduler executed, each paired with the stream ledger's quarantine record that names the source (same rule, 11 to 156 s later). |
| `count_agent_record.py` | Recomputes the counts from the two first files and writes `summary.json`. With `--ledger PATH` it reads a full ledger instead. |
| `summary.json` | The output of `count_agent_record.py`. |

## The numbers

Window: 2026-09-27T11:42:01Z to 2026-10-26T23:59:59Z (UTC).

| Quantity | Value |
|---|---|
| Actions executed | 359: 251 on the scheduler's own authority (`basis: direct`), 92 within a granted compute budget (`envelope`), 16 after an approval (`approval`) |
| Distinct cluster jobs submitted | 176 |
| Up to 2026-10-07T16:49:58Z | 306 actions (251, 39, 16) and 121 jobs, as counted on 2026-10-11 |
| After 2026-10-07 | 53 actions, all within a budget: builds, training, scoring and the decision of the registered follow-up experiments (levers L23H to L23L) |
| Most frequent actions | class-name resolution (L26) 129; source quarantine (L24) 16 |
| Failed steps | 34 (21 charged to the budget): 18 up to 2026-10-07; 16 jobs of the follow-up experiments after it (2 on 2026-10-12, 12 on 2026-10-21/22, 2 on 2026-10-25), each recorded with its cause in the follow-up's deviations 4, 5 and 6 (`docs/prereg/`) |
| Lane holds after two consecutive failed steps | 5: MAINT 2026-09-29 01:44 and 06:57; DATA 2026-09-29 17:00, 2026-10-02 08:34 and 2026-10-07 16:49 |
| Releases | 4 within the window, 3 through the owner's account and 1 by the scheduler; the data lane's hold of 2026-10-07 was released through the owner's account on 2026-10-27 02:05 |
| Automatic pauses | 3, on 2026-09-29, each resumed through the owner's account |
| Source quarantines | 16: rule D28 (copy of an evaluation image) 11 times on 2026-09-30 and once on 2026-10-01, rule D31 once on 2026-10-05 (the greenhouse collection, `zenodo_15808623`), rule D28 three times on 2026-10-06/07 |
| Census | 156 uploads, 2,952,594 files (counted with repeats across uploads): weed or crop boxes 67 uploads and 420,590 files; classification only 50 and 2,187,350; off-goal 35 and 290,323; plant boxes with unchecked content 4 and 54,331 |

The executed actions per UTC day, by basis, are in `summary.json` (`executed_per_utc_day`); they are the bars of the
paper's Fig. 1.

## How the files were made

- **The ledger extract.** Read only on the lab server on 2026-11-29 from
  `~/weed_llm_benchmark/results/framework/_brain/weed/inc/inc_campaign.jsonl` (6,449 lines then). Fields are copied
  as recorded, with four changes: account names are masked (`human:<owner>`); absolute file paths are replaced by
  `<path>`; free-text reasons are cut to 300 characters; and a trigger's citation list is reduced to its rule ids.
  Command lines (`argv`) are left out.
- **Reproduction.** `count_agent_record.py` on the extract gives the numbers above. The same counts taken directly on
  the full ledger on 2026-11-29 gave the same values, and the counts up to 2026-10-07 equal those recorded on
  2026-10-11 (306 = 251 + 39 + 16 actions; 121 jobs).
- **The census.** `census_uploads.csv` is the `uploads` list of the data census built on 2026-10-19 from the cluster's
  dataset registry snapshots (2026-05-26 to 2026-10-07), the collector's intake records and the dataset folders.
  Rows with no file and the human-provided reference data (CottonWeedDet12 and 3SeasonWeedDet10 copies) are not
  counted. A file count is not a count of distinct images: one dataset can appear in several uploads.
- **The quarantine pairs.** The scheduler's ledger records the quarantine actions without the source name. The names
  are those of the stream ledgers `results/framework/inc/stream/weed_stream_v1{,_fork1364}/ledger.jsonl` on the
  cluster (copies of 2026-10-11), whose quarantine records follow the actions one for one and cite the same rule.

## Notes on reading the record

- **Steps entered through the owner's account.** The ledger records every person-reserved step under the owner's
  account and does not show who entered it. From 2026-09-27 most of them were taken on the owner's behalf by a
  delegate under his written grant of 2026-09-30 (paper, Section 2.2).
- **Quarantines are not verdicts on the sources.** The 12 quarantines of 2026-09-30 and 2026-10-01 rested on false
  hash matches (pair cosine at most 0.744, against at least 0.896 for real copies), and rule D28 was amended on
  2026-10-03 to need the embedding's confirmation (`docs/CONTINUOUS_LOOP.md`, D28 and its amendment). The three
  sources quarantined on 2026-10-06/07 were re-uploads of CottonWeedDet12 (`docs/CONTINUOUS_LOOP.md`, DS1, DS.0
  item 2).
