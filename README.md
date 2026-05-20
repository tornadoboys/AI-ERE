# GEPR-LINAN: Geographic Entity and Place Relationship Extraction for Lin'an

This repository contains the source code used to construct the **GEPR-LinAn** dataset — a structured dataset of geographic entities and spatial relationships extracted from Song Dynasty classical Chinese texts on Lin'an (present-day Hangzhou).

The dataset is published as part of the following Scientific Data article:

> Chi Zhang, Fengchen Zhong, Zuohui Chen, Wei Wu, and Debao Pan. "A dataset of geographic entities and relationships from Song Dynasty texts on Lin'an." *Scientific Data*, 2026. https://doi.org/10.5281/zenodo.18974471

---

## Repository Structure

```
GEPR-LinAn/
├── Agent_ere_english.py   # ERE pipeline — prompts and comments in English
├── Agent_ere_chinese.py   # ERE pipeline — prompts and comments in Chinese (original)
└── README.md
```

---

## Overview

`Agent_ere_english.py` implements an LLM-based **Entity and Relation Extraction (ERE)** agent that jointly extracts geographic entities and their relationships from Classical Chinese geographical sentences in a single inference pass. The output is a structured JSON object containing:

- **Entities**: geographic entities classified into 24 predefined categories (e.g., palaces, temples, bridges, waterways, administrative divisions)
- **Relations**: spatial and topological relationships between entity pairs, classified into 33 predefined relation types (e.g., *located-at*, *contains*, *subordinate-to*, directional relations)

The agent uses a few-shot prompting strategy via an OpenAI-compatible chat API.

---

## Requirements

- Python 3.8+
- [openai](https://pypi.org/project/openai/) >= 1.0
- [tqdm](https://pypi.org/project/tqdm/)
- [typing_extensions](https://pypi.org/project/typing-extensions/)

Install dependencies:

```bash
pip install openai tqdm typing_extensions
```

---

## Usage

1. **Prepare input data**

   The input file must be a JSON array. Each record should contain at minimum a `"sentence"` field with a Classical Chinese text string:

   ```json
   [
     {"id": 1, "sentence": "大内在凤皇山之东，以临安府旧治子城增筑。"},
     {"id": 2, "sentence": "南曰丽正门，门外建东西阙亭、百官待漏院。"}
   ]
   ```

2. **Configure paths and API key**

   Edit the following lines in either script (`Agent_ere_english.py` or `Agent_ere_chinese.py`):

   ```python
   client = OpenAI(
       api_key="YOUR_API_KEY_HERE",
       base_url="YOUR_API_BASE_URL"
   )

   input_file  = r"path/to/input.json"
   output_file = r"path/to/output.json"
   ```

3. **Run**

   ```bash
   # English version
   python Agent_ere_english.py

   # Chinese version (original)
   python Agent_ere_chinese.py
   ```

4. **Output format**

   Each record in the output JSON is augmented with `"ner"`, `"relations"`, and `"status"` fields:

   ```json
   {
     "id": 1,
     "sentence": "大内在凤皇山之东，以临安府旧治子城增筑。",
     "ner": [["大内","宫殿"], ["凤皇山","山脉"], ["临安府","行政区划"]],
     "relations": [
       ["大内","宫殿","凤皇山","山脉","方位关系（东）"],
       ["大内","宫殿","临安府","行政区划","位于"]
     ],
     "status": "success"
   }
   ```

   The script supports **incremental processing**: if interrupted, re-running it will skip records already marked `"success"` and only retry failed ones.

---

## Entity Categories (24 types)

| Label | Description |
|-------|-------------|
| 官署 | Government office buildings |
| 行政区划 | Administrative divisions |
| 寺院 | Buddhist temples |
| 祭祀场所 | Ritual and sacrificial sites |
| 交通设施 | Transportation infrastructure |
| 学校 | Educational institutions |
| 宫殿 | Imperial palaces |
| 园林 | Gardens and scenic areas |
| 道观 | Taoist temples |
| 经济活动设施 | Economic and commercial facilities |
| 府邸宅邸 | Official and private residences |
| 山脉 | Mountains |
| 城市内部区划 | Urban internal divisions |
| 桥梁 | Bridges |
| 水系 | Water bodies |
| 军事设施 | Military facilities |
| 古迹 | Historic sites and ruins |
| 民居 | Common dwellings |
| 街道 | Streets and roads |
| 乡镇 | Townships and settlements |
| 暂殡处所 | Temporary burial sites |
| 水利设施 | Water conservancy works |
| 市民生活 | Civic commercial and entertainment venues |
| 社会福利设施 | Social welfare facilities |

---

## Relation Categories (33 types)

Includes spatial relations (*located-at*, *contains*, *subordinate-to*, *adjacent*, *bordering*, *distance*, *relocated*, *rebuilt-as*, *alias*, *former-name*, *renamed*, *starting-point*, *ending-point*, *converging*, *leads-to*) and 18 directional relations (east, south, west, north, northeast, southeast, southwest, northwest, inside, outside, left, right, above, below, front, behind, side, opposite).

---

## Dataset

The GEPR-LinAn dataset constructed using this code is publicly available on Zenodo:

**DOI:** [10.5281/zenodo.18974471](https://doi.org/10.5281/zenodo.18974471)

---

## Citation

If you use this code or dataset, please cite:

```bibtex
@dataset{zhang_2026_18974471,
  author    = {Zhang, Chi and Zhong, Fengchen and Chen, Zuohui and Wu, Wei and Pan, Debao},
  title     = {A dataset of geographic entities and relationships from Song Dynasty texts on Lin'an},
  month     = mar,
  year      = 2026,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.18974471},
  url       = {https://doi.org/10.5281/zenodo.18974471}
}
```

---

## License

The code in this repository is released under the [MIT License](https://opensource.org/licenses/MIT).
The dataset is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
