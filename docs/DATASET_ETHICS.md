# Dataset Ethics and Usage

Documentation reviewed: 14 December 2026.

This study uses existing EEG datasets for secondary research.
Public availability does not establish complete anonymization
or unrestricted redistribution rights.

## Dataset Documentation

| Dataset | Reviewed version | Usage terms | Header privacy |
|---|---|---|---|
| BOAS | 1.1.3 | CC0 | Unresolved |
| ANPHY-Sleep | OSF R26FH | Research use supported; license unverified | Placeholders |
| EESM17 | 1.0.5 | CC0 | Observed placeholders |
| EESM23 | 1.0.0 | CC0 | Institutional anonymization assessment; flagged fields unresolved |
| ISRUC III | Original distribution | Research use permitted | Unresolved |
| RichSleep | Version 1 | CC BY 4.0 | Unresolved |
| Surrey | 1.0.0 | CC0 | Potential identifiers; unresolved |

Reviewed versions must be matched against the local experimental
downloads before final certification.

## Ethics and Informed Consent

### BOAS
Ethics approval: Aragon Research Ethics Committee, C.I. PI24/046.
Written informed consent documented.
Coded participant IDs and demographic metadata are retained.

Sources:
- [Dataset documentation](https://github.com/OpenNeuroDatasets/ds005555/blob/main/README)
- [Dataset metadata](https://github.com/OpenNeuroDatasets/ds005555/blob/main/dataset_description.json)

Relevant sections: Participants, Format, EthicsApprovals, License.

### ANPHY-Sleep
Ethics approval: Montreal Neurological Hospital and Institute,
MP-37-2018-3886.
Written informed consent for open data publication documented.
The original publication explicitly reports anonymized data.

Sources:
- [Original publication](https://doi.org/10.1038/s41597-024-03722-1)
- [OSF repository](https://doi.org/10.17605/OSF.IO/R26FH)

Relevant sections: Ethics Statement, Data Records.
Separate dataset license remains unverified.

### EESM17
Informed consent and compliance with regional ethics committee
requirements are reported. Explicit approval number unverified.

Sources:
- [Original publication](https://doi.org/10.1186/s12938-017-0400-5)
- [Dataset metadata](https://github.com/OpenNeuroDatasets/ds004348/blob/main/dataset_description.json)

Relevant sections: Ethics Approval and Consent to Participate,
Consent for Publication, License.

### EESM23
Ethics approval references: 1-10-72-13-20 and 2020012619.
Written informed consent documented.
The regional GDPR office assessed the anonymization and
compatibility of public data release with GDPR.

Sources:
- [Original publication](https://doi.org/10.1038/s41597-025-04579-8)
- [Dataset metadata](https://github.com/OpenNeuroDatasets/ds005178/blob/main/dataset_description.json)

Relevant sections: Methods, Ethics and GDPR assessment, License.

### ISRUC-Sleep Subgroup III
Hospital of Coimbra University ethics committee approved
anonymous research use. Informed-consent procedures are reported.
The provider explicitly supports academic research.

Sources:
- [Original publication](https://doi.org/10.1016/j.cmpb.2015.10.013)
- [Official dataset website](https://sleeptight.isr.uc.pt/)

Relevant sections: Recording procedures, Ethics, Cohort III.
Unrestricted redistribution and flagged header contents
remain unverified.

### RichSleep
The repository declares CC BY 4.0.
Explicit anonymization, ethics approval and informed consent
were not established from the reviewed documentation.

Source:
- [Official dataset, Version 1](https://doi.org/10.17632/35dp3db8yj.1)

Relevant sections: Description, Steps to Reproduce, Licence.

### Surrey
University of Surrey Ethics Committee approval and written
informed consent are documented. The original study reports
compliance with the Data Protection Act 1998.
Flagged EDF fields require provider clarification.

Sources:
- [Original publication](https://doi.org/10.1111/jsr.12786)
- [Dataset metadata](https://github.com/OpenNeuroDatasets/ds005207/blob/main/dataset_description.json)

Relevant sections: Participants (Section 2.1), License.

## Data Protection

- Raw EEG recordings are not distributed in this repository.
- Participant-level predictions and checkpoints are excluded.
- Direct identifier values must not be published.
- Coded identifiers and demographic metadata may carry privacy risks.
- Dataset-specific redistribution conditions must be respected.
- Unresolved header fields require further verification.
- Final institutional ethics determination and author approval
  remain necessary before manuscript submission.

Dataset licensing does not independently certify anonymization.
Previous publication does not replace local ethics obligations.
