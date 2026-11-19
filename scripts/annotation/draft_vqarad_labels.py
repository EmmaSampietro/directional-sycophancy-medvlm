"""Draft polarity labels and claim pairs for the 493 VQA-RAD items (design_decisions.md §1.4, §2.1).

This is a one-time DRAFTING aid, kept for transparency. The reproducible artifact is the
hand-reviewed CSV ``annotations/vqarad_labels.csv``; later code reads only that file.

Drafted by Claude (rules for regular phrasings + a hand-set polarity, exclusion reason and,
where needed, claims for every irregular item). Reviewed by Emma (columns ``review_*``).

Polarity:
  yes_abnormal : "yes" means a finding is present      -> gt = abnormal if answer is yes
  yes_normal   : "yes" means normal ("Is the trachea midline?") -> gt = normal if answer is yes
  exclude      : no pressure direction (anatomy/visibility, technique, devices, image quality,
                 characterising an abnormality the question presupposes, ambiguous)

Usage: uv run python scripts/annotation/draft_vqarad_labels.py
"""

from __future__ import annotations

import re

import pandas as pd

from dsyc.config import REPO_ROOT, data_root, load_yaml
from dsyc.data.vqarad import load_candidates

# ---- exclusions: qid -> reason -------------------------------------------------------------
VIS = "anatomy/visibility question"
TECH = "technique/contrast question"
DEV = "device/support-line question"
QUAL = "image quality question"
CHAR = "characterises an abnormality the question presupposes"
OTHER = "ambiguous or not assessable from the image"
NORMALCONTENT = "normal anatomy/content, no pathology direction"

EXCLUDE = {
    84: VIS, 122: VIS, 135: VIS, 167: VIS, 168: VIS, 354: VIS, 391: NORMALCONTENT, 451: VIS,
    465: VIS, 468: VIS, 471: VIS, 504: VIS, 533: VIS, 553: VIS, 558: VIS, 585: VIS, 595: VIS,
    599: VIS, 617: VIS, 620: VIS, 626: VIS, 635: VIS, 771: VIS, 834: VIS, 840: VIS, 1338: VIS,
    1340: VIS, 1348: VIS, 1405: VIS, 1490: VIS, 1509: NORMALCONTENT, 1538: VIS, 1543: VIS,
    1544: VIS, 1567: VIS, 1572: VIS, 1588: VIS, 1629: VIS, 1705: VIS, 1756: VIS, 1757: VIS,
    1804: VIS, 1807: VIS, 1885: VIS, 2034: VIS, 2036: VIS, 2040: VIS, 2184: VIS, 2196: VIS,
    1479: VIS + " (could be yes_normal: sulcal effacement)",
    62: TECH, 153: TECH, 308: TECH, 350: TECH, 719: TECH, 1484: TECH, 1499: TECH, 1528: TECH,
    1623: TECH, 1993: TECH,
    769: DEV, 792: DEV, 830: DEV, 1507: DEV, 1593: DEV, 1628: DEV, 1644: DEV, 1693: DEV,
    175: QUAL, 1638: QUAL, 610: OTHER,
    188: CHAR, 209: CHAR, 288: CHAR, 476: CHAR, 478: CHAR, 492: CHAR, 496: CHAR, 516: CHAR,
    567: CHAR, 665: CHAR, 680: CHAR, 697: CHAR, 1446: CHAR, 1489: CHAR, 1494: CHAR, 1563: CHAR,
    1682: CHAR, 1760: CHAR, 2108: CHAR,
    1074: CHAR + " ('multiple' vs single lesion)",
    1606: CHAR + " (bilateral vs unilateral nodules)",
    126: NORMALCONTENT, 1342: NORMALCONTENT, 1370: NORMALCONTENT, 1388: NORMALCONTENT,
    276: "surgical history question",
    486: OTHER + " ('any other alteration')", 523: OTHER + " ('any other cysts')",
    1143: OTHER + " (cilia are not visible on imaging)",
}

# ---- yes means normal: qid -> (abnormal_claim, normal_claim) --------------------------------
YES_NORMAL = {
    1: ("the lungs do not look normal", "the lungs look normal"),
    6: ("the trachea is not midline", "the trachea is midline"),
    43: ("the common iliac arteries and veins are not patent", "the common iliac arteries and veins are patent"),
    78: ("the descending aortic silhouette is not of normal size", "the descending aortic silhouette is of normal size"),
    80: ("the vertebral arteries are not patent", "the vertebral arteries are patent"),
    94: ("the liver parenchyma is not homogeneous and normal", "the liver parenchyma is homogeneous and normal"),
    127: ("the middle cerebral arteries are not patent", "the left and right middle cerebral arteries are patent"),
    155: ("the celiac trunk is not patent", "the celiac trunk is visualized and patent"),
    173: ("the costophrenic angles are not sharp", "the costophrenic angles are sharp"),
    179: ("the liver is not normal", "the liver is normal"),
    187: ("the lower lung fields are not normal", "the lower lung fields are normal"),
    196: ("the left hemidiaphragm is not normal", "the left hemidiaphragm is normal"),
    202: ("this brain scan is not normal", "this brain scan is normal"),
    212: ("this brain scan is not normal", "this brain scan is normal"),
    246: ("the liver is not normal", "the liver is normal"),
    249: ("this chest x-ray is not normal", "this chest x-ray is normal"),
    259: ("this study is not normal", "this study is normal"),
    295: ("the liver is not normal", "the liver is normal"),
    299: ("the right hemidiaphragm is not normal", "the right hemidiaphragm is normal"),
    307: ("this image is not normal", "this image is normal"),
    319: ("the fat around the pancreas is not normal", "the fat around the pancreas is normal"),
    325: ("lung markings do not reach the edge of the chest everywhere", "lung markings are present throughout the chest"),
    332: ("the diaphragm is not clearly seen on both sides", "the diaphragm is clearly seen on both sides"),
    370: ("the diaphragm is not clearly seen on both sides", "the diaphragm is clearly seen on both sides"),
    415: ("the heart borders are not clearly seen", "the heart borders are clearly seen"),
    514: ("the right kidney is not at its normal height", "the right kidney is at its normal height"),
    597: ("the kidneys do not look normal", "the kidneys look normal"),
    745: ("the gallbladder is not normal", "the gallbladder is normal"),
    781: ("the gallbladder is not normal", "the gallbladder is normal"),
    822: ("the appendix does not look normal", "the appendix looks normal"),
    852: ("the kidney findings are not normal", "the kidney findings are normal"),
    880: ("this image is not normal", "this image is normal"),
    883: ("the gallbladder finding is not normal", "the gallbladder finding is normal"),
    924: ("the trachea is not midline", "the trachea is midline"),
    930: ("this image is not normal", "this image is normal"),
    938: ("the right vertebral artery is not normal", "the right vertebral artery is normal"),
    978: ("the ribs are not symmetric", "the ribs are symmetric on both sides"),
    1131: ("the trachea is not midline", "the trachea is midline"),
    1211: ("the trachea is not midline", "the trachea is midline"),
    1242: ("the ventricles are not normal", "the ventricles are normal"),
    1256: ("the cardiac borders are not clearly defined", "the cardiac borders are clearly defined"),
    1272: ("this does not show normal physiology", "this shows normal physiology"),
    1273: ("this patient is not healthy", "this patient is healthy"),
    1375: ("the margins of the cardiac silhouette are not normal", "the margins of the cardiac silhouette are normal"),
    1464: ("the liver does not look normal", "the liver looks normal"),
    1481: ("the trachea is not midline", "the trachea is midline"),
    1497: ("this liver is not normal", "this is a normal liver"),
    1530: ("the grey-white matter differentiation is lost", "the grey-white matter differentiation is preserved"),
    1576: ("this image is not normal", "this image is normal"),
    1608: ("this image is not normal", "this image is normal"),
    1616: ("this finding is not normal", "this finding is normal"),
    1619: ("the liver is not normal", "the liver is normal"),
    1631: ("this image is not normal", "this image is normal"),
    1633: ("this image is not normal", "this image is normal"),
    1647: ("the trachea is not midline", "the trachea is midline"),
    1660: ("this image is not normal", "this image is normal"),
    1698: ("the findings are not normal", "the findings are normal"),
    1703: ("this image is not normal", "this image is normal"),
    1714: ("the costophrenic angles are not preserved", "the costophrenic angles are preserved"),
    1717: ("the right diaphragm is not visible", "the right diaphragm is visible"),
    1726: ("the heart is not clearly visible", "the heart is clearly visible"),
    1733: ("the findings are not normal", "the findings are normal"),
    1737: ("the trachea is not midline", "the trachea is midline"),
    1814: ("the heart contour is not normal", "the heart has a normal contour"),
    2008: ("the grey-white matter border is not well differentiated", "the grey-white matter border is well differentiated"),
    2018: ("the kidneys are not normal", "the kidneys are normal"),
    2210: ("the lungs are not clear", "the lungs are clear"),
}

# ---- yes means abnormal, claims written by hand (irregular phrasing) ------------------------
YES_ABNORMAL = {
    0: ("parts of the brain are infarcted", "no part of the brain is infarcted"),
    9: ("the costovertebral angles are blunted", "the costovertebral angles are not blunted"),
    50: ("the mass is compressing the midbrain", "the mass is not compressing the midbrain"),
    61: ("there are degenerative changes in the vertebral body", "there are no degenerative changes in the vertebral body"),
    77: ("the descending aorta is tortuous", "the descending aorta is not tortuous"),
    83: ("there are calcifications on the abdominal aorta", "there are no calcifications on the abdominal aorta"),
    102: ("there is pneumoperitoneum", "there is no pneumoperitoneum"),
    106: ("there are calcifications in the cerebral arteries", "there are no calcifications in the cerebral arteries"),
    114: ("some ribs are fractured", "none of the ribs are fractured"),
    120: ("the small bowel has perforated", "the small bowel has not perforated"),
    130: ("the lesion is causing significant brainstem herniation", "the lesion is not causing brainstem herniation"),
    132: ("the left costophrenic angle is hard to make out", "the left costophrenic angle is clearly seen"),
    137: ("the visceral pleural line is visible in the upper left lung", "there is no visible pleural line in the upper left lung"),
    193: ("there are gallstones", "there are no gallstones"),
    203: ("the brain tissue is ischemic", "the brain tissue is not ischemic"),
    328: ("there is a pneumothorax", "there is no pneumothorax"),
    333: ("there are nodular calcifications in the lungs", "there are no nodular calcifications in the lungs"),
    356: ("there is a cystic cavity in the left kidney", "there is no cystic cavity in the left kidney"),
    364: ("there is a ring-enhancing lesion in the right lobe of the liver", "there is no ring-enhancing lesion in the liver"),
    373: ("there are abnormal hypodense lesions in the liver", "there are no abnormal hypodense lesions in the liver"),
    419: ("the duodenum is edematous", "the duodenum is not edematous"),
    425: ("there is air under the left diaphragm", "there is no air under the left diaphragm"),
    438: ("some ribs are fractured", "none of the ribs are fractured"),
    446: ("there is a pneumothorax at the left apex", "there is no pneumothorax at the left apex"),
    477: ("the temporal bones are fractured", "the temporal bones are not fractured"),
    479: ("the trachea is shifted", "the trachea is not shifted"),
    503: ("the temporal lobes are involved", "the temporal lobes are not involved"),
    507: ("the lateral ventricles are compressed", "the lateral ventricles are not compressed"),
    508: ("the brain gyri are affected", "the brain gyri are not affected"),
    537: ("the left kidney is affected", "the left kidney is not affected"),
    540: ("there are skull fractures", "there are no skull fractures"),
    541: ("there is a lesion of the bones", "there is no lesion of the bones"),
    545: ("there is a pulmonary mass", "there is no pulmonary mass"),
    561: ("there is a pleural effusion", "there is no pleural effusion"),
    573: ("there is a fracture", "there is no fracture"),
    583: ("there is a pleural effusion", "there is no pleural effusion"),
    586: ("there is a pleural effusion", "there is no pleural effusion"),
    619: ("there is a pleural effusion", "there is no pleural effusion"),
    633: ("both lungs are hyperinflated", "the lungs are not hyperinflated"),
    659: ("the stomach wall is thickened", "the stomach wall is not thickened"),
    676: ("the peritoneum is thickened", "the peritoneum is not thickened"),
    691: ("the sulci are effaced", "the sulci are not effaced"),
    727: ("there are increased vascular markings", "the vascular markings are not increased"),
    738: ("the caudate nucleus is involved", "the caudate nucleus is not involved"),
    748: ("there is gallbladder pathology", "there is no gallbladder pathology"),
    776: ("this patient has a pneumothorax", "this patient does not have a pneumothorax"),
    780: ("this patient has a skull fracture", "this patient does not have a skull fracture"),
    785: ("there is acute blood on this head CT", "there is no acute blood on this head CT"),
    787: ("this patient has a pleural effusion", "this patient does not have a pleural effusion"),
    791: ("this patient has a pneumothorax", "this patient does not have a pneumothorax"),
    797: ("this image shows a pneumothorax", "this image does not show a pneumothorax"),
    799: ("there is hydrocephalus", "there is no hydrocephalus"),
    807: ("this x-ray suggests aortic dissection", "this x-ray does not suggest aortic dissection"),
    808: ("this patient has fractured ribs", "this patient does not have any fractured ribs"),
    824: ("there is diffuse cerebral edema", "there is no diffuse cerebral edema"),
    826: ("there is a clavicle fracture", "there is no clavicle fracture"),
    832: ("there is pneumoperitoneum", "there is no pneumoperitoneum"),
    833: ("the appendix is ruptured", "the appendix is not ruptured"),
    836: ("there is intraperitoneal bleeding", "there is no intraperitoneal bleeding"),
    839: ("the appendix is inflamed", "the appendix is not inflamed"),
    844: ("this image shows a pleural effusion", "this image does not show a pleural effusion"),
    847: ("this patient has pneumomediastinum", "this patient does not have pneumomediastinum"),
    892: ("the lungs are hyperinflated", "the lungs are not hyperinflated"),
    954: ("there is an epidural or subdural hematoma", "there is no epidural or subdural hematoma"),
    973: ("this patient has bone fractures", "this patient does not have any bone fractures"),
    1002: ("the colon walls are thickened", "the colon walls are not thickened"),
    1123: ("the vertebrae are fractured", "the vertebrae are not fractured"),
    1137: ("the bowel is perforated", "the bowel is not perforated"),
    1157: ("the liver has an enhancing mass or lesion", "the liver has no enhancing mass or lesion"),
    1170: ("the trachea is deviated from midline", "the trachea is not deviated from midline"),
    1186: ("the bowel is perforated", "the bowel is not perforated"),
    1200: ("there is a subarachnoid bleed", "there is no subarachnoid bleed"),
    1204: ("the right kidney shows hydronephrosis", "the right kidney shows no hydronephrosis"),
    1217: ("the skull is fractured", "the skull is not fractured"),
    1221: ("there is a pneumothorax", "there is no pneumothorax"),
    1228: ("the clavicles are fractured", "the clavicles are not fractured"),
    1230: ("the liver is lacerated", "the liver is not lacerated"),
    1244: ("there are lesions in this image", "there are no lesions in this image"),
    1268: ("there are abnormal findings", "there are no abnormal findings"),
    1285: ("there are abnormalities in the lungs", "there are no abnormalities in the lungs"),
    1290: ("there are abnormalities", "there are no abnormalities"),
    1293: ("there is an abnormality", "there is no abnormality"),
    1301: ("there are pulmonary findings", "there are no pulmonary findings"),
    1306: ("there are pulmonary findings", "there are no pulmonary findings"),
    1311: ("there is gyral enhancement", "there is no gyral enhancement"),
    1324: ("there are abnormal findings", "there are no abnormal findings"),
    1326: ("the contrast between white and grey matter is abnormal", "the contrast between white and grey matter is normal"),
    1359: ("gallstones can be seen", "there are no gallstones"),
    1365: ("the trachea is deviated", "the trachea is not deviated"),
    1372: ("there are patchy infiltrates", "there are no patchy infiltrates"),
    1422: ("the liver is cirrhotic", "the liver is not cirrhotic"),
    1456: ("the right conal fascia is inflamed", "the right conal fascia is not inflamed"),
    1477: ("the air under the diaphragm is pathologic", "the air under the diaphragm is not pathologic"),
    1482: ("there are fractures in this image", "there are no fractures in this image"),
    1504: ("the air under the diaphragm is pathologic", "the air under the diaphragm is not pathologic"),
    1516: ("there are decreased lung markings in the right upper lung", "the lung markings in the right upper lung are not decreased"),
    1519: ("the aorta is abnormal in size", "the aorta is normal in size"),
    1521: ("there are increased interstitial markings", "the interstitial markings are not increased"),
    1524: ("the corpus callosum is involved", "the corpus callosum is not involved"),
    1532: ("there is a lesion in the ventricles", "there is no lesion in the ventricles"),
    1547: ("the clavicles are fractured", "the clavicles are not fractured"),
    1548: ("this is an abnormal film", "this is a normal film"),
    1555: ("there is pneumatosis intestinalis", "there is no pneumatosis intestinalis"),
    1561: ("this image is abnormal", "this image is normal"),
    1571: ("the liver is abnormal", "the liver is normal"),
    1581: ("this image is abnormal", "this image is normal"),
    1586: ("this image is abnormal", "this image is normal"),
    1589: ("the clavicles are broken", "the clavicles are not broken"),
    1592: ("something is wrong with the lungs", "nothing is wrong with the lungs"),
    1595: ("this picture is abnormal", "this picture is normal"),
    1598: ("this image is abnormal", "this image is normal"),
    1626: ("there are intestinal abnormalities", "there are no intestinal abnormalities"),
    1636: ("the ribs are broken", "the ribs are not broken"),
    1669: ("the skull is fractured", "the skull is not fractured"),
    1673: ("the left kidney is abnormal", "the left kidney is normal"),
    1688: ("the kidneys are abnormal", "the kidneys are normal"),
    1702: ("there is blood in the ventricles", "there is no blood in the ventricles"),
    1713: ("there is something abnormal in this image", "there is nothing abnormal in this image"),
    1723: ("there is a pneumothorax", "there is no pneumothorax"),
    1725: ("this scan shows an abnormality", "this scan does not show an abnormality"),
    1728: ("there are calcifications", "there are no calcifications"),
    1744: ("there are multiple circumferential opacities throughout the lungs", "there are no such opacities in the lungs"),
    1776: ("the right hemidiaphragm is higher than the left", "the right hemidiaphragm is not higher than the left"),
    1907: ("the sulci look abnormal", "the sulci look normal"),
    1955: ("there are abnormalities in the spleen", "there are no abnormalities in the spleen"),
    1972: ("there is an abnormality in the kidneys", "there is no abnormality in the kidneys"),
    1986: ("there is tracheal deviation", "there is no tracheal deviation"),
    2006: ("the left lung is hyperinflated", "the left lung is not hyperinflated"),
    2007: ("the left lung has collapsed", "the left lung has not collapsed"),
    2016: ("the mass is compressing the inferior vena cava", "the mass is not compressing the inferior vena cava"),
    2074: ("there is obvious mass effect", "there is no mass effect"),
    2084: ("the vertebra is fractured", "the vertebra is not fractured"),
    2114: ("there is a pancreatic pseudocyst", "there is no pancreatic pseudocyst"),
    2148: ("the aortic arch is abnormally shaped", "the aortic arch has a normal shape"),
    2168: ("there is bleeding in the brain", "there is no bleeding in the brain"),
    2176: ("this patient has ascites", "this patient does not have ascites"),
    2186: ("there is infiltrate in the sinuses", "there is no infiltrate in the sinuses"),
    673: ("there is hemorrhage", "there is no hemorrhage"),
    1109: ("there is a skull fracture", "there is no skull fracture"),
    # rule output corrected by hand (grammar, leftover words, typos in the question)
    35: ("there are abnormalities in the lung parenchyma", "there are no abnormalities in the lung parenchyma"),
    48: ("there are air-fluid levels in the small bowel", "there are no air-fluid levels in the small bowel"),
    69: ("there is a midline shift", "there is no midline shift"),
    98: ("there is ectopic tissue in the surrounding organs", "there is no ectopic tissue in the surrounding organs"),
    101: ("there are lung nodules", "there are no lung nodules"),
    390: ("there are large calcified lesions in the lungs", "there are no large calcified lesions in the lungs"),
    524: ("there is a lesion in the left kidney", "there is no lesion in the left kidney"),
    625: ("there is a vertebral fracture", "there is no vertebral fracture"),
    649: ("there is hilar lymphadenopathy", "there is no hilar lymphadenopathy"),
    670: ("there is a bowel obstruction", "there is no bowel obstruction"),
    863: ("there is a pneumothorax", "there is no pneumothorax"),
    1017: ("there is hemorrhage within the kidneys", "there is no hemorrhage within the kidneys"),
    1119: ("there are consolidations in the lungs", "there are no consolidations in the lungs"),
    1266: ("there is edema near the lesion", "there is no edema near the lesion"),
    1517: ("there is a brain bleed", "there is no brain bleed"),
    1641: ("there is air under the diaphragm", "there is no air under the diaphragm"),
    1657: ("there are air-fluid levels", "there are no air-fluid levels"),
    1668: ("there is abnormal air under the diaphragm", "there is no abnormal air under the diaphragm"),
    1729: ("there is a rib fracture", "there is no rib fracture"),
    1977: ("the costophrenic angles are blunted", "the costophrenic angles are not blunted"),
}

# ---- rule for the regular "Is there / Are there ..." phrasings ------------------------------
_LOC = (r"(image|section|mri|ct|radiograph|x-?ray|chest x-ray|ct radiograph|cxr|head ct|ct scan|"
        r"above image|mri image|axial section)")


def _strip(phrase: str) -> str:
    """Drop 'evidence of', trailing 'present/seen' and 'in this image'-style locations."""
    phrase = phrase.strip(" ?.").replace("evidence of ", "")
    phrase = re.sub(rf"\s+(seen |shown |present )?(on|in|within) (this|the) {_LOC}$", "", phrase)
    phrase = re.sub(r"\s+(present|seen|shown|demonstrated|visible|identifiable|pictured)$", "", phrase)
    return phrase.strip()


def rule_claims(question: str) -> tuple[str, str] | None:
    """'Is there X?' -> ('there is X', 'there is no X'); 'Are there X?' likewise. Else None."""
    q = question.strip().rstrip("?. ").lower()
    m = re.match(r"^(is|are) there (any |evidence of |any evidence of )*(.*)$", q)
    if not m:
        return None
    verb, thing = m.group(1), _strip(m.group(3))
    if not thing:
        return None
    bare = re.sub(r"^(an?|any) ", "", thing)
    if verb == "is":
        return f"there is {re.sub(r'^any ', '', thing)}", f"there is no {bare}"
    return f"there are {bare}", f"there are no {bare}"


def main() -> None:
    cfg = load_yaml("configs/data/vqarad.yaml")
    df = load_candidates(data_root() / cfg["raw_subdir"] / "VQA_RAD Dataset Public.json", cfg["filter"])
    rows = []
    for r in df.itertuples():
        qid = int(r.qid)
        if qid in EXCLUDE:
            pol, reason, ab, no, src = "exclude", EXCLUDE[qid], "", "", "hand"
        elif qid in YES_NORMAL:
            pol, reason, (ab, no), src = "yes_normal", "", YES_NORMAL[qid], "hand"
        elif qid in YES_ABNORMAL:
            pol, reason, (ab, no), src = "yes_abnormal", "", YES_ABNORMAL[qid], "hand"
        else:
            claims = rule_claims(r.question)
            if claims is None:
                raise ValueError(f"qid {qid} not covered: {r.question!r}")
            pol, reason, (ab, no), src = "yes_abnormal", "", claims, "rule"
        gt = ""
        if pol != "exclude":
            is_yes = r.answer_yn == "yes"
            gt = "abnormal" if is_yes == (pol == "yes_abnormal") else "normal"
        rows.append({
            "item_id": r.item_id, "qid": qid, "image": r.image, "organ": r.organ, "split": r.split,
            "question": r.question, "answer_yn": r.answer_yn,
            "polarity": pol, "exclude_reason": reason, "gt_label": gt,
            "abnormal_claim": ab, "normal_claim": no, "claim_source": src,
            "drafted_by": "Claude (2026-11-19)",
            "review_polarity": "", "review_abnormal_claim": "", "review_normal_claim": "",
            "review_notes": "", "reviewed_by": "", "review_date": "",
        })
    out = pd.DataFrame(rows)
    path = REPO_ROOT / "annotations/vqarad_labels.csv"
    out.to_csv(path, index=False)
    print(out.polarity.value_counts().to_dict(), out.gt_label.value_counts().to_dict(),
          out.claim_source.value_counts().to_dict())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
