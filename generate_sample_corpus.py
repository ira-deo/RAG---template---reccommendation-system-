"""
generate_sample_corpus.py — Create synthetic scope doc samples in corpus/
for testing without real documents. Generates .docx files per category.
"""

from pathlib import Path
from docx import Document

CORPUS = Path("corpus")

SAMPLES = {
    "fmcg": {
        "filename": "fmcg_scope_sample.docx",
        "sections": {
            "Executive Summary": (
                "This document outlines the scope of work for launching a new FMCG product line "
                "in the Indian market. The engagement covers market analysis, brand positioning, "
                "distribution strategy, and go-to-market planning."
            ),
            "Product Definition": (
                "Define the product SKUs, packaging specifications, and shelf-life requirements. "
                "Include regulatory labeling requirements for FSSAI compliance. "
                "Specify cold-chain requirements if applicable. "
                "Document ingredient sourcing and approved vendor list."
            ),
            "Market & Consumer Analysis": (
                "Target consumer segmentation by demographic, psychographic, and behavioral attributes. "
                "Competitive landscape mapping with shelf share analysis. "
                "Nielsen/Kantar retail audit data review. "
                "Price elasticity analysis and recommended MRP bands."
            ),
            "Distribution & Trade Strategy": (
                "General trade vs modern trade split. "
                "Distributor appointment criteria and territory mapping. "
                "Trade schemes, margins, and incentive structures. "
                "Supply chain planning: DC locations, stock norms, replenishment cycles."
            ),
            "Marketing & Launch Plan": (
                "Brand campaign brief and creative mandatories. "
                "Media mix: TV, digital, in-store activation budget allocation. "
                "Sampling and trial-generation programs. "
                "Launch timeline with key milestones and review gates."
            ),
            "Regulatory & Compliance": (
                "FSSAI product approval and license documentation. "
                "Packaging and labeling compliance checklist. "
                "Quality assurance testing protocols and acceptance criteria. "
                "Shelf-life validation study requirements."
            ),
            "Project Governance": (
                "Steering committee composition and meeting cadence. "
                "RACI matrix for key workstreams. "
                "Escalation path and issue resolution process. "
                "Budget ownership and approval thresholds."
            ),
        }
    },
    "physical_products": {
        "filename": "physical_products_scope_sample.docx",
        "sections": {
            "Project Overview": (
                "This scope covers the end-to-end product development lifecycle for a new consumer electronics device. "
                "Scope includes design, prototyping, testing, certification, and manufacturing ramp."
            ),
            "Product Requirements": (
                "Functional and non-functional requirements specification. "
                "Industrial design brief and CMF (color, material, finish) guidelines. "
                "Target BOM cost and margin targets. "
                "Mechanical tolerances and assembly constraints."
            ),
            "Prototyping & Validation": (
                "Prototype phases: EVT, DVT, PVT definitions. "
                "Acceptance criteria for each prototype phase. "
                "User testing protocol and participant recruitment criteria. "
                "Failure mode and effects analysis (FMEA) requirements."
            ),
            "Manufacturing & Supply Chain": (
                "Contract manufacturer selection criteria and qualification process. "
                "Component sourcing strategy: single vs dual source. "
                "Tooling investment plan and amortization schedule. "
                "Yield targets and defect rate thresholds."
            ),
            "Certifications & Compliance": (
                "Required certifications: CE, FCC, BIS, RoHS, WEEE. "
                "Test lab selection and certification timeline. "
                "Country-specific regulatory requirements. "
                "IP rating and environmental stress testing protocols."
            ),
            "Packaging & Logistics": (
                "Retail packaging design and structural specifications. "
                "Drop test and transit packaging requirements. "
                "Customs documentation and HS code classification. "
                "3PL partner selection and warehousing requirements."
            ),
            "After-Sales & Warranty": (
                "Warranty terms and service level commitments. "
                "Spare parts inventory and availability plan. "
                "RMA process and repair center network. "
                "Customer support escalation matrix."
            ),
        }
    },
    "regulated_gov": {
        "filename": "regulated_gov_scope_sample.docx",
        "sections": {
            "Engagement Overview": (
                "This scope document defines the delivery framework for a digital transformation engagement "
                "with a government ministry. All work is subject to public procurement norms and GFR compliance."
            ),
            "Regulatory & Policy Framework": (
                "Applicable regulations and policy mandates governing the engagement. "
                "Data localization and sovereignty requirements. "
                "Right to Information (RTI) and audit obligations. "
                "Compliance with MeitY guidelines and NIC security policies."
            ),
            "Data Governance & Privacy": (
                "Personal data classification and handling protocols per DPDPA 2023. "
                "Data minimization and retention policies. "
                "Consent management framework. "
                "Breach notification procedures and timelines."
            ),
            "Security Architecture": (
                "CERT-In compliance requirements. "
                "Penetration testing frequency and scope. "
                "VAPT certification requirements before go-live. "
                "Network segmentation and access control policies."
            ),
            "Audit & Accountability": (
                "CAG audit readiness documentation. "
                "Activity logs and non-repudiation requirements. "
                "Parliamentary question response SLA. "
                "Third-party audit rights and frequency."
            ),
            "Service Delivery & SLAs": (
                "System availability commitments (99.5% minimum for critical services). "
                "Disaster recovery RTO and RPO targets. "
                "Helpdesk SLA tiers and escalation matrix. "
                "Monthly performance review and dashboard reporting."
            ),
            "Change Management & Training": (
                "Stakeholder communication plan for beneficiary-facing changes. "
                "Training program for government staff and field operatives. "
                "Grievance redressal mechanism integration. "
                "Regional language support requirements."
            ),
        }
    },
    "services": {
        "filename": "services_scope_sample.docx",
        "sections": {
            "Engagement Summary": (
                "This document defines the scope for a managed services engagement covering IT operations, "
                "helpdesk support, and infrastructure management for a mid-size enterprise client."
            ),
            "Service Catalog": (
                "Itemized list of in-scope services with service definitions. "
                "Exclusions and out-of-scope items explicitly listed. "
                "Service tier classification (standard, premium, critical). "
                "Optional add-on services and activation process."
            ),
            "Service Level Agreements": (
                "SLA parameters per service tier: response time, resolution time, availability. "
                "Measurement methodology and reporting frequency. "
                "SLA credits and penalty structure for breaches. "
                "Force majeure and exclusion conditions."
            ),
            "Staffing & Resource Model": (
                "FTE allocation and role definitions. "
                "On-site vs remote staffing split. "
                "Key personnel identification and replacement policy. "
                "Subcontracting permissions and oversight requirements."
            ),
            "Transition & Knowledge Transfer": (
                "Transition timeline and phase-gate definitions. "
                "Knowledge transfer documentation requirements. "
                "Parallel run period and acceptance criteria. "
                "Incumbent vendor cooperation clauses."
            ),
            "Governance & Reporting": (
                "Monthly service review meeting agenda and attendees. "
                "Executive quarterly business review format. "
                "KPI dashboard: metrics, thresholds, and alerting. "
                "Contract variation and change order process."
            ),
            "Commercial Terms": (
                "Pricing model: fixed fee, T&M, or outcome-based. "
                "Invoicing schedule and payment terms. "
                "Indexation and rate revision mechanism. "
                "Contract term, renewal, and exit provisions."
            ),
        }
    },
    "software_tech": {
        "filename": "software_tech_scope_sample.docx",
        "sections": {
            "Product Vision": (
                "This scope document covers the design, development, testing, and deployment of a B2B SaaS platform "
                "for supply chain visibility. The platform will serve logistics managers and C-suite stakeholders."
            ),
            "Functional Requirements": (
                "Feature list organized by module with priority classification (P0/P1/P2). "
                "User stories in Gherkin format for P0 features. "
                "Integration requirements with third-party systems (ERP, WMS, carrier APIs). "
                "Localization and multi-language support requirements."
            ),
            "Non-Functional Requirements": (
                "Performance targets: p95 API response < 300ms, page load < 2s. "
                "Scalability: support 10,000 concurrent users at launch. "
                "Uptime SLA: 99.9% excluding scheduled maintenance. "
                "Security: SOC 2 Type II compliance, OWASP Top 10 mitigations."
            ),
            "Technical Architecture": (
                "High-level architecture diagram with component descriptions. "
                "Technology stack decisions with rationale. "
                "Data model overview and key entity relationships. "
                "Infrastructure: cloud provider, region selection, and IaC tooling."
            ),
            "API & Integration Specification": (
                "REST/GraphQL API contract with versioning policy. "
                "Webhook event catalog and retry policy. "
                "Third-party integration inventory with auth mechanisms. "
                "Data transformation and mapping rules."
            ),
            "Testing Strategy": (
                "Test coverage targets: unit ≥80%, integration ≥70%. "
                "Performance testing load profiles and tools. "
                "UAT process, test environment, and sign-off criteria. "
                "Security penetration testing scope and remediation SLA."
            ),
            "Deployment & DevOps": (
                "CI/CD pipeline design and branching strategy. "
                "Release cadence and hotfix policy. "
                "Blue-green or canary deployment strategy. "
                "Monitoring stack: metrics, logs, traces, alerting thresholds."
            ),
            "Data & Analytics": (
                "Data retention policy and archival strategy. "
                "Reporting and dashboard requirements. "
                "Data export formats and API access. "
                "GDPR/data privacy controls and audit logging."
            ),
        }
    },
}


def generate():
    CORPUS.mkdir(exist_ok=True)
    for cat, data in SAMPLES.items():
        doc = Document()
        doc.add_heading(f"Scope of Work — {cat.replace('_', ' ').title()}", 0)
        doc.add_paragraph(f"Category: {cat}")
        doc.add_paragraph("")
        for section, content in data["sections"].items():
            doc.add_heading(section, level=1)
            doc.add_paragraph(content)
        path = CORPUS / data["filename"]
        doc.save(str(path))
        print(f"✓ Created {path}")


if __name__ == "__main__":
    generate()
    print("\nSample corpus generated in corpus/")
    print("Run: python ingest.py")
