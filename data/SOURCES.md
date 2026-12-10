# Knowledge-base documents

Download these public documents into `data/docs/`, **renamed as shown**. The
evaluation matches retrieved sources by file name: anything starting `pm-kisan`,
`pmfby` or `tnau`. Then run `python scripts/ingest.py`.

| Save as | Document | Link |
|---|---|---|
| `pm-kisan-operational-guidelines.pdf` | PM-KISAN Operational Guidelines (revised 29.03.2020), Ministry of Agriculture & Farmers Welfare | https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines(English).pdf |
| `pm-kisan-faq.pdf` | PM-KISAN Revised FAQs | https://pmkisan.gov.in/Documents/RevisedFAQ.pdf |
| `pm-kisan-faq-pib-2021.pdf` | PM-KISAN FAQs, PIB, Nov 2021 (includes exclusion criteria) | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2021/nov/doc2021112361.pdf |
| `pmfby-operational-guidelines-2023.pdf` | PMFBY Operational Guidelines 2023 (effective Kharif 2023). Official source is pmfby.gov.in; this copy is hosted by an empanelled insurer | https://www.icicilombard.com/docs/default-source/assets/marketing/docs/operational_guidelines_pmfby.pdf |
| `tnau-crop-production-guide-2020.pdf` | Crop Production Guide: Agriculture 2020, TNAU & TN Directorate of Agriculture (rice, millets, pulses, oilseeds...) | https://agritech.tnau.ac.in/pdf/AGRICULTURE.pdf |
| `pjtsau-agro-technologies-2022-23.pdf` | Agro Technologies 2022-23, Professor Jayashankar Telangana Agricultural University | https://pjtau.edu.in/files/publications/2024/Agro-Technilogies-2022-23.pdf |

## Notes

- **Use the English PDFs.** Some Hindi government PDFs use legacy fonts, so the
  extracted text comes out as garbage (e.g. "ननधध" instead of "निधि"). The
  multilingual embeddings already let Telugu and Hindi questions match English text.
- **Check freshness.** The PM-KISAN guidelines are from 2020; rules such as
  mandatory eKYC came later. The assistant can only be as current as its documents.
  Add newer circulars if you find them, and mention the document dates in the README.
- The TNAU guide is long (~400 pages). Ingestion prints a warning for pages with
  little text (scanned pages or images). That is expected.
- Keep the total under ~50 MB so the repo stays easy to clone and deploy.
