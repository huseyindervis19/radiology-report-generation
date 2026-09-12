from pathlib import Path

from scripts.prepare_iu_xray import parse_report, prepare_iu_xray, select_representative_image


def write_sample_xml(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<eCitation>
  <uId id="CXR999"/>
  <MedlineCitation>
    <Article>
      <Abstract>
        <AbstractText Label="COMPARISON">None.</AbstractText>
        <AbstractText Label="INDICATION">Chest pain.</AbstractText>
        <AbstractText Label="FINDINGS">No pneumothorax. Heart size is normal.</AbstractText>
        <AbstractText Label="IMPRESSION">No acute cardiopulmonary abnormality.</AbstractText>
      </Abstract>
    </Article>
  </MedlineCitation>
  <parentImage id="CXR999_1_IM-0001-1001">
    <caption>Frontal chest radiograph.</caption>
  </parentImage>
  <parentImage id="CXR999_2_IM-0001-2001">
    <caption>Lateral chest radiograph.</caption>
  </parentImage>
</eCitation>
""",
        encoding="utf-8",
    )


def test_parse_report_extracts_sections_and_multiple_images(tmp_path):
    reports_dir = tmp_path / "reports"
    images_dir = tmp_path / "images"
    reports_dir.mkdir()
    images_dir.mkdir()
    xml_path = reports_dir / "sample.xml"
    write_sample_xml(xml_path)
    (images_dir / "CXR999_1_IM-0001-1001.png").write_bytes(b"fake")

    report = parse_report(xml_path, images_dir)

    assert report.study_id == "CXR999"
    assert len(report.images) == 2
    assert report.findings.startswith("No pneumothorax")
    assert "No acute cardiopulmonary abnormality" in report.target_report
    selected = select_representative_image(report.images)
    assert selected is not None
    assert selected.image_id == "CXR999_1_IM-0001-1001"
    assert selected.selected_view == "frontal"


def test_prepare_iu_xray_writes_idempotent_csv(tmp_path):
    reports_dir = tmp_path / "reports"
    images_dir = tmp_path / "images"
    output_csv = tmp_path / "processed" / "reports.csv"
    reports_dir.mkdir()
    images_dir.mkdir()
    write_sample_xml(reports_dir / "sample.xml")
    (images_dir / "CXR999_1_IM-0001-1001.png").write_bytes(b"fake")

    first_rows = prepare_iu_xray(reports_dir, images_dir, output_csv)
    first_content = output_csv.read_text(encoding="utf-8")
    second_rows = prepare_iu_xray(reports_dir, images_dir, output_csv)
    second_content = output_csv.read_text(encoding="utf-8")

    assert first_rows == second_rows
    assert first_content == second_content
    assert "study_id,image_id,image_path,findings,impression,target_report" in first_content
    assert "CXR999_1_IM-0001-1001" in first_content
    assert "CXR999_2_IM-0001-2001" in first_content


def test_prepare_iu_xray_skips_rows_without_image_path_by_default(tmp_path):
    reports_dir = tmp_path / "reports"
    images_dir = tmp_path / "images"
    output_csv = tmp_path / "processed" / "reports.csv"
    reports_dir.mkdir()
    images_dir.mkdir()
    write_sample_xml(reports_dir / "sample.xml")

    rows = prepare_iu_xray(reports_dir, images_dir, output_csv)

    assert rows == []
    assert output_csv.read_text(encoding="utf-8").startswith("study_id,image_id,image_path")
