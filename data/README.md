# Survey data

The source is the [registered supplement](https://osf.io/jgs57/) to Danioni and Barni, [Value priorities, impression management and self-deceptive enhancement](https://doi.org/10.1080/00224545.2020.1778619). Use the archived SPSS file, including the original missing responses. The [registration](https://api.osf.io/v2/registrations/jgs57/) specifies [no license](https://api.osf.io/v2/licenses/563c1cf88c5e4a3877f9e965/). Obtain the files directly from the authors' archive. This repository omits respondent records and questionnaire wording.

| Original file | SHA-256 |
| --- | --- |
| [Data.sav](https://osf.io/download/8dr2v/) | `e77276a728c79badb2fc86efbd924df71a16daad2e4e1477959c4262e5e1c71b` |
| [Questionnaire.pdf](https://osf.io/download/4ec3t/) | `70707193f182230533d1c66964b693e19690aa1c88381388d7cc55dd0455f646` |

[items.csv](items.csv) maps the 114 selected columns to joint factors, signs, category ranges and counts of missing answers. Item suffixes identify the question within each scale. Use the supplied SVS columns ending in r as stored. There are 58 SVS items (−1 to 7), 40 PVQ items (1 to 6) and 16 BIDR items (1 to 6). The eight impression management items are BIDR 2, 3, 6, 8, 10, 13, 15 and 16. Only 6 and 10 have a positive key. The remaining eight BIDR questions measure self-deceptive enhancement.

The importer verifies the SPSS checksum and reads only those columns. Missing cells stay blank. Among 224 respondents, 127 SVS, 77 PVQ and 20 BIDR responses are missing. The joint fit uses all 25,312 observed responses. Each follow-up fit requires complete answers on its value items and the eight impression management items. Those fits reverse negatively keyed items before estimation and adjust the signed response-shift covariance accordingly. See [sample sizes](../results/means.csv).
