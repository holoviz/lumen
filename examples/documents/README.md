# Example PDFs

Three two-page summaries from the U.S. Geological Survey's *Mineral Commodity Summaries 2025* (January 2025, DOI `10.3133/mcs2025`), used in the [Chat with a folder of PDFs](../../docs/get-started/documents.md) tutorial.

## Files, sources and licence

All three files are U.S. Federal Government works published by the U.S. Geological Survey and are in the public domain under 17 U.S.C. § 105 (see [USGS Information Policies and Instructions](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits)).

| File | Chapter | Source URL | Licence |
| --- | --- | --- | --- |
| `usgs-mcs2025-cobalt.pdf` | Cobalt (pp. 62-63) | https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-cobalt.pdf | Public domain (U.S. Government work, 17 U.S.C. § 105) |
| `usgs-mcs2025-lithium.pdf` | Lithium (pp. 110-111) | https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-lithium.pdf | Public domain (U.S. Government work, 17 U.S.C. § 105) |
| `usgs-mcs2025-rare-earths.pdf` | Rare Earths (pp. 144-145) | https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-rare-earths.pdf | Public domain (U.S. Government work, 17 U.S.C. § 105) |

## Try them with Lumen

Install the document extras and serve the folder from a directory that has no `flowdash.yaml`:

```bash
pip install 'lumen[docs]'
lumen serve --documents examples/documents --agent-model openrouter:openai/gpt-6-luna --show
```
