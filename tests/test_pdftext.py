"""Text from filing attachments: PDFs with a text layer, PDFs inside ZIP files, Word files."""
import zipfile

from indiaew import pdftext

LETTER = ("We hereby inform you that M/s ABC and Co, Chartered Accountants, have resigned as the statutory "
          "auditors of the Company with effect from 14 August 2019, citing non-availability of information "
          "required for the audit of the financial statements for the year ended 31 March 2019.")


def make_pdf(path, text):
    """A one-page PDF with a text layer, written by hand so the tests need no PDF library."""
    stream = f"BT /F1 9 Tf 20 750 Td ({text}) Tj ET".encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1400 792] "
               b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def test_pdf_with_text_layer(tmp_path):
    text, how = pdftext.read_text(make_pdf(tmp_path / "letter.pdf", LETTER))
    assert how == "text"
    assert "resigned as the statutory auditors" in text


def test_pdf_inside_zip(tmp_path):
    # until about 2018 many companies attached a ZIP file with the PDF inside
    pdf = make_pdf(tmp_path / "inner.pdf", LETTER)
    with zipfile.ZipFile(tmp_path / "filing.zip", "w") as z:
        z.write(pdf, "Rating letter.PDF")
        z.writestr("readme.txt", "not a pdf")
    text, how = pdftext.read_text(tmp_path / "filing.zip")
    assert how == "zip: text"
    assert "statutory auditors" in text


def test_zip_without_pdf(tmp_path):
    with zipfile.ZipFile(tmp_path / "empty.zip", "w") as z:
        z.writestr("note.txt", "nothing")
    assert pdftext.zip_text(tmp_path / "empty.zip") == ("", "zip: no pdf")


def test_cut_off_zip_is_unreadable_not_an_error(tmp_path):
    whole = tmp_path / "whole.zip"
    with zipfile.ZipFile(whole, "w") as z:
        z.writestr("letter.pdf", b"%PDF-1.4 " + b"x" * 5000)
    cut = tmp_path / "cut.zip"
    cut.write_bytes(whole.read_bytes()[:200])   # starts with "PK" like a ZIP, but the archive is missing
    assert pdftext.read_text(cut) == ("", "zip: unreadable")


def test_word_file(tmp_path):
    with zipfile.ZipFile(tmp_path / "letter.docx", "w") as z:
        z.writestr("word/document.xml", "<w:document><w:body><w:p><w:t>Payment default of Rs 5 crore</w:t></w:p></w:body></w:document>")
    text, how = pdftext.read_text(tmp_path / "letter.docx")
    assert how == "text" and "Payment default of Rs 5 crore" in text


def test_broken_pdf_gives_empty_text(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 this is not really a pdf")
    assert pdftext.pdf_text(bad) == ""
