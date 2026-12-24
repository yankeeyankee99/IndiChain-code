#!/usr/bin/env python3
"""Deterministic offline unit tests for IndiChain v3.4 Milestone M1 (ontology barriers & pure-function gates)."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
CHAIN_DIR = ROOT / "chain"
if str(CHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(CHAIN_DIR))

from libraries import Paper  # noqa: E402
from engine.ontology import check_anatomical_organ_mismatch  # noqa: E402
from engine.gates import (  # noqa: E402
    compile_all_stem_groups,
    entity_in_sentence,
    expand_forms,
    extract_linking_sentences,
    is_bipolar_collapsed_node,
    is_endpoint_echo_node,
    is_generic_process_glue_node,
    is_oncology_text,
    is_tautological_hop,
    passes_paper_gate,
)


class TestOntologyV34Barriers(unittest.TestCase):
    def test_oncology_cell_line_expanded_terms_blocked_non_c04_and_allowed_c04(self):
        onco_nodes = [
            "Colorectal adenocarcinoma proliferation",
            "Cholangiocarcinoma cell invasion",
            "Hepatocarcinoma migration",
            "Glioblastoma stem cell renewal",
            "Neuroblastoma differentiation arrest",
            "Osteosarcoma metastasis",
            "Lymphoma B-cell survival",
            "Myeloma plasma cell expansion",
            "Tumorigenic transformation",
            "Oncogenic signaling cascade",
            "Adrenal neoplasm growth",
            "Mouse xenograft tumor growth",
            "LNCaP androgen signaling",
            "PC-3 prostate cell motility",
            "DU145 invasion",
            "HT-29 epithelial proliferation",
            "WPMY1 stromal proliferation",
            "HCT116 cell cycle arrest",
            "MDA-MB-231 migration",
            "SKOV3 ovarian survival",
        ]
        for node in onco_nodes:
            with self.subTest(blocked_non_c04=node):
                res = check_anatomical_organ_mismatch(
                    node,
                    "D004827",
                    ["C10.228.140.490"],
                    target_forms=["KLK4"],
                    disease_forms=["Epilepsy"],
                )
                self.assertTrue(res.startswith("organ_mismatch:oncology_cell_line"), f"Expected oncology block for {node!r}, got {res!r}")

                res_c04 = check_anatomical_organ_mismatch(
                    node,
                    "D011471",
                    ["C04.588.945.440.770"],
                    target_forms=["KLK4"],
                    disease_forms=["Prostatic Neoplasms"],
                )
                self.assertEqual(res_c04, "", f"Expected C04 exemption for {node!r}, got {res_c04!r}")

    def test_hepg2_caco2_tnf_and_benign_tumors_not_false_triggered_in_ontology(self):
        safe_nodes = [
            "HepG2 hepatocyte bile acid uptake",
            "Caco-2 intestinal transepithelial transport",
            "Tumor necrosis factor alpha signaling",
            "Tumour necrosis factor receptor activation",
            "Benign pituitary adenoma hormone secretion",
            "Benign adrenal neoplasm cortisol excess",
            "Non-malignant tumor growth",
        ]
        for node in safe_nodes:
            with self.subTest(safe_node=node):
                res = check_anatomical_organ_mismatch(
                    node,
                    "D008105",
                    ["C06.552.150"],
                    target_forms=["NR1H4"],
                    disease_forms=["Liver Cirrhosis, Biliary"],
                )
                self.assertEqual(res, "", f"Unexpected organ mismatch for {node!r}: {res!r}")

    def test_cardiac_sodium_current_and_ion_channel_barriers(self):
        for node in ("Cardiac sodium current modulation", "Cardiac ion channel activation"):
            with self.subTest(node=node):
                res_pain = check_anatomical_organ_mismatch(
                    node,
                    "D010149",
                    ["C23.888.592.612"],
                    target_forms=["SCN10A"],
                    disease_forms=["Postoperative Pain"],
                )
                self.assertTrue(res_pain.startswith("organ_mismatch:cardiac_myocardium"), res_pain)

                res_hf = check_anatomical_organ_mismatch(
                    node,
                    "D006333",
                    ["C14.280.434"],
                    target_forms=["SCN5A"],
                    disease_forms=["Heart Failure"],
                )
                self.assertEqual(res_hf, "")

    def test_cns_brain_parenchyma_barrier_blocks_non_neural_and_allows_cns_ophthalmic_pain_multisystem(self):
        for node in ("Microglial M1-like pro-inflammatory activation", "Astrocyte-derived exosome signaling"):
            with self.subTest(node=node):
                res_renal = check_anatomical_organ_mismatch(
                    node,
                    "D005922",
                    ["C12.200.777", "C20.111.525"],
                    disease_forms=["Glomerulonephritis, IGA"],
                )
                self.assertTrue(res_renal.startswith("organ_mismatch:cns_brain_parenchyma"), res_renal)
                self.assertEqual(
                    check_anatomical_organ_mismatch(node, "D004827", ["C10.228.140"], disease_forms=["Epilepsy"]),
                    "",
                )
                self.assertEqual(
                    check_anatomical_organ_mismatch(node, "D008180", ["C17.300.480"], disease_forms=["SLE"]),
                    "",
                )

    def test_target_home_organ_synonym_never_exempts_incompatible_disease(self):
        # Target synonym ("Retinal guanylyl cyclase 1") must NOT exempt ocular parenchyma on non-C11 disease (COPD)
        self.assertEqual(
            check_anatomical_organ_mismatch(
                "Retinal inner plexiform layer thinning",
                "D029424",
                ["C08.381.495.389"],
                target_forms=["GUCY2D", "Retinal guanylyl cyclase 1"],
                disease_forms=["Chronic Obstructive Pulmonary Disease"],
            ),
            "organ_mismatch:ocular_parenchyma(retinal)",
        )
        # Ocular disease tree C11 or retinal disease_forms remains allowed
        self.assertEqual(
            check_anatomical_organ_mismatch(
                "Retinal inner plexiform layer thinning",
                "D012162",
                ["C11.768"],
                target_forms=["GUCY2D", "Retinal guanylyl cyclase 1"],
                disease_forms=["Retinal Degeneration"],
            ),
            "",
        )
        self.assertEqual(
            check_anatomical_organ_mismatch(
                "Retinal inner plexiform layer thinning",
                "D000000",
                ["C23.888"],
                target_forms=["GUCY2D"],
                disease_forms=["Retinal Degeneration"],
            ),
            "",
        )


class TestGatesOncologyText(unittest.TestCase):
    def test_is_oncology_text_positives_and_safeguards(self):
        positives = [
            "HT-29 colorectal adenocarcinoma cells were treated with KLK4.",
            "Prostate Cancer-Associated Kallikrein-Related Peptidase 4 expression.",
            "Cholangiocarcinoma and hepatocarcinoma progression in xenografts.",
            "Glioblastoma U-87 and U251 neuroblastoma tumorigenic assays.",
            "Osteosarcoma, lymphoma, and multiple myeloma cell survival.",
            "LNCaP, PC-3, DU145, WPMY1, HCT116, MDA-MB-231, and SKOV3 lines.",
            "Oncogenic transformation and metastatic neoplasm formation.",
        ]
        for txt in positives:
            with self.subTest(pos=txt):
                self.assertTrue(is_oncology_text(txt), f"Expected True for {txt!r}")

        negatives = [
            "Tumor necrosis factor alpha (TNF) activates TNFR1 signaling.",
            "Anti-tumour necrosis factor therapy reduces mucosal inflammation.",
            "Benign pituitary adenoma causes Cushing syndrome via ACTH hypersecretion.",
            "Non-malignant adrenal tumor and non-cancerous neoplasm of the gland.",
            "HepG2 cells were used to assay FXR-dependent bile acid transport.",
            "Caco-2 monolayers model intestinal epithelial permeability.",
            "Bile acid homeostasis in primary human hepatocytes.",
        ]
        for txt in negatives:
            with self.subTest(neg=txt):
                self.assertFalse(is_oncology_text(txt), f"Expected False for {txt!r}")

        self.assertTrue(is_oncology_text("HepG2 hepatocellular carcinoma cell line"))
        self.assertTrue(is_oncology_text("Caco-2 colorectal adenocarcinoma cells"))
        self.assertTrue(is_oncology_text("Benign pituitary adenoma versus invasive pituitary carcinoma"))


class TestGatesBipolarCollapsedNode(unittest.TestCase):
    def test_bipolar_detected_and_coexpressed_same_polarity_preserved(self):
        bipolar_nodes = [
            "Macrophage M1/M2 polarization",
            "M1 and M2 polarization",
            "Th1/Th2 polarization",
            "Th17-Treg imbalance",
            "T cell STAT3/STAT5 phosphorylation balance",
            "Pro-/anti-inflammatory cytokine switch",
            "Pro-inflammatory and anti-inflammatory cytokine imbalance",
            "RANKL/OPG ratio",
            "Renal 1α-hydroxylase inhibition and 24-hydroxylase stimulation",
            "A inhibition, B stimulation",
            "Suppression of A and upregulation of B",
            "STAT3 activation and SOCS3 inhibition",
            "Pathway X activation/inhibition",
            "Increased IL-17 and decreased IL-10",
            "Upregulated STAT3 and downregulated STAT5",
            "Elevated FGF23 and reduced calcitriol",
        ]
        for node in bipolar_nodes:
            with self.subTest(bipolar=node):
                self.assertTrue(is_bipolar_collapsed_node(node), f"Expected bipolar True for {node!r}")

        unipolar_nodes = [
            "T cell IL-21 and IL-17 secretion",
            "OSTalpha/OSTbeta upregulation",
            "CD80 and CD86 upregulation",
            "FGFR1c-Klotho co-receptor complex signaling",
            "Blockade of T cell activation",
            "Suppression of STAT3 phosphorylation and activation",
            "Suppression of NLRP3 inflammasome and caspase-1 activation",
            "Inhibition of JAK1 and STAT3 activation",
            "Blockade of IL-17 and IL-21 induction",
            "Monocyte/macrophage polarization",
            "Angiotensin-converting enzyme imbalance",
            "Monocyte-derived macrophage polarization",
            "Protein and antigen signaling",
            "Intestinal mucosal IgA1 B-cell class switching",
            "ERK1/2 phosphorylation",
        ]
        for node in unipolar_nodes:
            with self.subTest(unipolar=node):
                self.assertFalse(is_bipolar_collapsed_node(node), f"Expected bipolar False for {node!r}")


class TestGatesGenericProcessGlue(unittest.TestCase):
    def test_generic_process_glue_does_not_exempt_cell_or_organelle_prefixes(self):
        glue_nodes = [
            "B cell proliferation",
            "Hippocampal neuronal apoptosis",
            "Liver peroxisomal hydrogen peroxide generation",
            "Endothelial ER stress activation",
            "Monocyte/macrophage apoptosis dysregulation",
            "Reactive oxygen species",
            "Oxidative stress",
            "H2O2 production",
            "Endoplasmic reticulum stress",
            "Glucose consumption",
            "Lactate production",
            "Glutamine metabolism",
            "Cellular proliferation",
            "Apoptotic cell death",
            "Autophagy",
        ]
        for node in glue_nodes:
            with self.subTest(glue=node):
                self.assertTrue(is_generic_process_glue_node(node, target="BTK", disease="SLE"))

        # Exempted when exact phrase is part of target or disease
        self.assertFalse(is_generic_process_glue_node("Oxidative stress signaling", target="SOD1", disease="Oxidative Stress"))
        self.assertFalse(is_generic_process_glue_node("B cell apoptosis", target="Apoptosis regulator Bcl-2", disease="SLE"))

        # Specific non-glue hubs remain False
        self.assertFalse(is_generic_process_glue_node("Myocardial fibrosis", target="GUCY1A1", disease="Heart Failure"))
        self.assertFalse(is_generic_process_glue_node("Renal proximal tubule phosphate reabsorption", target="FGF23", disease="XLH"))


class TestGatesStrictCaseShortSymbolAndStemTrim(unittest.TestCase):
    def test_strict_case_symbols_block_mixed_case_homonyms_only_when_requested(self):
        rho_forms = ["RHO", "Rhodopsin", "Opsin-2"]
        s_mixed = "Rho-mediated actomyosin contractility promotes gouty inflammation."
        s_caps = "Autosomal dominant RHO mutations impair phototransduction."
        s_caps_hyph = "RHO-mediated phototransduction drives visual recovery."
        s_alias = "Misfolded rhodopsin accumulates in photoreceptors."

        # Strict mode blocks mixed-case "Rho" while keeping "RHO" and long alias "rhodopsin"
        self.assertFalse(entity_in_sentence(s_mixed, rho_forms, strict_case_symbols=["RHO"]))
        self.assertTrue(entity_in_sentence(s_caps, rho_forms, strict_case_symbols=["RHO"]))
        self.assertTrue(entity_in_sentence(s_caps_hyph, rho_forms, strict_case_symbols=["RHO"]))
        self.assertTrue(entity_in_sentence(s_alias, rho_forms, strict_case_symbols=["RHO"]))

        # MET homonym check
        self.assertFalse(
            entity_in_sentence(
                "Dietary Met restriction reduces oxidative stress in aging.",
                ["MET", "Hepatocyte growth factor receptor"],
                strict_case_symbols=["MET"],
            )
        )
        self.assertTrue(
            entity_in_sentence(
                "Hepatocyte MET activation promotes liver regeneration.",
                ["MET", "Hepatocyte growth factor receptor"],
                strict_case_symbols=["MET"],
            )
        )

        # Non-disambiguated targets (empty strict_case_symbols) remain case-insensitive
        self.assertTrue(entity_in_sentence("Mouse Btk deficiency impairs B cell activation.", ["BTK"]))
        self.assertTrue(entity_in_sentence("Murine Syk phosphorylation mediates Fc signaling.", ["SYK"]))

    def test_extract_linking_sentences_strict_left_right_symbols(self):
        p_homonym = Paper(
            "3001",
            "Rho GTPase in gout",
            "Rho-mediated actomyosin contractility enhances MSU crystal inflammation.",
            date(2019, 1, 1),
            "pubmed",
            pmid="3001",
        )
        p_true = Paper(
            "3002",
            "RHO in retinal degeneration",
            "Mutant RHO misfolding triggers retinal photoreceptor inflammation.",
            date(2019, 1, 2),
            "pubmed",
            pmid="3002",
        )
        kept = extract_linking_sentences(
            [p_homonym, p_true],
            ["RHO", "Rhodopsin"],
            ["inflammation"],
            date(2020, 1, 1),
            strict_left_symbols=["RHO"],
        )
        self.assertEqual([r["pmid"] for r in kept], ["3002"])

        # Backward compatibility without strict_left_symbols
        kept_default = extract_linking_sentences(
            [p_homonym, p_true],
            ["RHO", "Rhodopsin"],
            ["inflammation"],
            date(2020, 1, 1),
        )
        self.assertEqual({r["pmid"] for r in kept_default}, {"3001", "3002"})

    def test_generic_trim_process_nouns_prevents_over_trimming(self):
        for phrase, forbidden_heads in [
            ("Endothelial calcium influx signaling", ["calcium", "influx", "signaling"]),
            ("Peroxisomal H2O2 efflux", ["h2o2", "efflux"]),
            ("Endothelial calcium homeostasis", ["calcium", "homeostasis"]),
            ("Peroxisomal oxidative overload", ["oxidative", "overload"]),
        ]:
            stems = compile_all_stem_groups([phrase])
            for grp in stems:
                heads = [g[0] for g in grp]
                self.assertNotEqual(heads, forbidden_heads, f"Over-trimmed {phrase!r} to {stems!r}")

        f_ala = expand_forms("mitochondrial 5-aminolevulinic acid synthesis")
        self.assertTrue(
            entity_in_sentence(
                "Hepatic ALAS1 catalyzes synthesis of 5-aminolevulinate in heme biosynthesis.",
                f_ala,
            )
        )


class TestGatesBotanicalAndDepth2Echo(unittest.TestCase):
    def test_expanded_botanical_filter_rejects_plant_papers_unless_mammalian(self):
        plant_snippets = [
            ("Grapevine stilbene", "Stilbene accumulation in grapevine Vitis vinifera leaves under drought."),
            ("Tobacco Nicotiana", "Nicotiana tabacum tobacco seedling chlorophyll and stomata closure."),
            ("Rice Oryza", "Oryza sativa rice xylem and phloem transport during photosynthesis."),
            ("Wheat maize soybean", "Wheat Triticum aestivum, maize, and soybean Glycine max cotyledon extracts."),
            ("Solanum horticultural", "Horticultural Solanum lycopersicum photosynthetic stress response."),
        ]
        for idx, (title, text) in enumerate(plant_snippets, start=4001):
            with self.subTest(plant=title):
                p = Paper(str(idx), title, text, date(2016, 1, 1), "pubmed", pmid=str(idx))
                self.assertFalse(passes_paper_gate(p, date(2020, 1, 1)))

        p_mammal = Paper(
            "4100",
            "Grapevine stilbene in human hepatocytes",
            "Stilbene extract from grapevine reduced lipid accumulation in human hepatocytes and mice.",
            date(2016, 1, 1),
            "pubmed",
            pmid="4100",
        )
        self.assertTrue(passes_paper_gate(p_mammal, date(2020, 1, 1)))

    def test_depth2_target_prefix_echo_without_breaking_receptor_or_transport(self):
        # Depth >= 2 target-mediated/dependent/induced echo loops MUST be blocked
        self.assertTrue(is_endpoint_echo_node("CFTR-mediated HCO3- exit", ["CFTR"], ["Cystic Fibrosis"], depth=2))
        self.assertTrue(is_endpoint_echo_node("CFTR-dependent chloride secretion", ["CFTR"], ["Cystic Fibrosis"], depth=3))
        self.assertTrue(is_endpoint_echo_node("ROCK2-induced myofibroblast activation", ["ROCK2"], ["GVHD"], depth=2))

        # Depth == 1 Start node allowed
        self.assertFalse(is_endpoint_echo_node("CFTR-mediated HCO3- exit", ["CFTR"], ["Cystic Fibrosis"], depth=1))

        # Receptor / ligand / binding / agonist / antagonist and non-prefix nodes preserved at depth >= 2
        self.assertFalse(is_endpoint_echo_node("Parathyroid FGF23 receptor signaling", ["FGF23"], ["XLH"], depth=2))
        self.assertFalse(is_endpoint_echo_node("FGF23-mediated FGFR1 receptor activation", ["FGF23"], ["XLH"], depth=2))
        self.assertFalse(is_endpoint_echo_node("CFTR-mediated ligand binding", ["CFTR"], ["Cystic Fibrosis"], depth=2))
        self.assertFalse(
            is_endpoint_echo_node(
                "DRG voltage-gated sodium channel upregulation",
                ["SCN10A", "PN3", "Sodium channel protein type 10 subunit alpha"],
                ["Postoperative Pain"],
                depth=2,
            )
        )

        # Transport rules in is_tautological_hop remain untouched
        self.assertFalse(is_tautological_hop("Bile acid transport", "Bile acid accumulation", ["NR1H4", "FXR"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
