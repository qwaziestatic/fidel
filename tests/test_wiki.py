"""Wikitext cleaning and dump reading (src/fidel/ingest/wiki.py, dump.py)."""

import bz2

from fidel.ingest.dump import articles_file, dump_dates, iter_pages
from fidel.ingest.wiki import article_url, clean_wikitext, is_disambiguation

ARTICLE = """{{የቦታ መረጃ
| ስም = አዲስ አበባ
| ሕዝብ = 3,384,569
}}'''አዲስ አበባ''' የ[[ኢትዮጵያ]] [[ዋና ከተማ]] ናት።<ref>ምንጭ ጽሑፍ</ref> ከተማዋ በ[[1878|፲፰፻፸፰]] ተቆረቆረች።
[[ስዕል:Addis.jpg|thumb|የከተማው ፎቶ]]
<!-- የተደበቀ አስተያየት -->

== ታሪክ ==
ከተማዋ እቴጌ ጣይቱ በመረጡት ቦታ ተመሠረተች። [http://example.org የውጭ ገጽ] http://bare.example.org

{| class="wikitable"
| ሠንጠረዥ || ውሂብ
|}

== ታዋቂ ቦታዎች ==
{{ዝርዝር}}

== ማጣቀሻ ==
<references/>
* አንድ መጽሐፍ

== ደግሞ ይዩ ==
* [[ኢትዮጵያ]]

[[መደብ : የኢትዮጵያ ከተሞች]]
[[en:Addis Ababa]]
__NOTOC__
"""


def test_keeps_prose_and_link_text():
    text = clean_wikitext(ARTICLE)
    assert text.startswith("አዲስ አበባ የኢትዮጵያ ዋና ከተማ ናት። ከተማዋ በ፲፰፻፸፰ ተቆረቆረች።")
    assert "ከተማዋ እቴጌ ጣይቱ በመረጡት ቦታ ተመሠረተች። የውጭ ገጽ" in text


def test_drops_templates_refs_files_tables_comments_and_magic_words():
    text = clean_wikitext(ARTICLE)
    for gone in ("3,384,569", "ምንጭ ጽሑፍ", "thumb", "የከተማው ፎቶ", "ሠንጠረዥ", "አስተያየት", "NOTOC"):
        assert gone not in text
    assert "bare.example.org" not in text


def test_drops_reference_and_see_also_sections_categories_and_interwiki():
    text = clean_wikitext(ARTICLE)
    assert "አንድ መጽሐፍ" not in text
    assert "የኢትዮጵያ ከተሞች" not in text
    assert "Addis Ababa" not in text
    assert text.count("ኢትዮጵያ") == 1  # only the link in the first sentence


def test_headings_are_paragraphs_and_empty_sections_go():
    paragraphs = clean_wikitext(ARTICLE).split("\n\n")
    assert "ታሪክ" in paragraphs
    assert "ታዋቂ ቦታዎች" not in paragraphs  # its only content was a template
    assert paragraphs[-1] != "ታሪክ"


def test_text_is_nfc_without_extra_whitespace():
    text = clean_wikitext("ሀ   ለ​\n\n\n\nመ")
    assert text == "ሀ ለ​\n\nመ"  # zero-width chars are kept: only NFC + whitespace


def test_disambiguation_template():
    assert is_disambiguation("ፍቺዎች:\n* [[ሀ]]\n{{መንታ}}")
    assert is_disambiguation("{{Disambig}}")
    assert not is_disambiguation("{{European year A.D. disambiguation head}} ጽሑፍ")


def test_article_url_is_percent_encoded():
    assert article_url("አዲስ አበባ") == (
        "https://am.wikipedia.org/wiki/%E1%8A%A0%E1%8B%B2%E1%88%B5_%E1%8A%A0%E1%89%A0%E1%89%A3"
    )


def test_dump_dates_newest_first():
    html = '<a href="20261101/">x</a> <a href="20261201/">y</a> <a href="latest/">z</a>'
    assert dump_dates(html) == ["20261201", "20261101"]


def test_articles_file_needs_a_finished_job():
    name = "amwiki-20261201-pages-articles.xml.bz2"
    files = {name: {"size": 10, "sha1": "ab", "url": f"/amwiki/20261201/{name}"}}
    done = {"jobs": {"articlesdump": {"status": "done", "files": files}}}
    info = articles_file("amwiki", "20261201", done)
    assert info.sha1 == "ab" and info.url.endswith(name) and info.size == 10
    running = {"jobs": {"articlesdump": {"status": "in-progress", "files": files}}}
    assert articles_file("amwiki", "20261201", running) is None


def test_iter_pages_reads_bz2_xml(tmp_path):
    xml = """<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
  <page><title>ሀ</title><ns>0</ns><id>7</id>
    <revision><id>99</id><timestamp>2026-01-02T03:04:05Z</timestamp><text>ጽሑፍ።</text></revision>
  </page>
  <page><title>ለ</title><ns>0</ns><id>8</id><redirect title="ሀ" />
    <revision><id>100</id><timestamp>2026-01-02T03:04:05Z</timestamp>
      <text>#REDIRECT [[ሀ]]</text></revision>
  </page>
</mediawiki>"""
    path = tmp_path / "dump.xml.bz2"
    path.write_bytes(bz2.compress(xml.encode("utf-8")))
    pages = list(iter_pages(path))
    assert [(p.page_id, p.title, p.redirect) for p in pages] == [(7, "ሀ", False), (8, "ለ", True)]
    assert pages[0].revision_id == 99 and pages[0].text == "ጽሑፍ።"
    assert pages[0].timestamp == "2026-01-02T03:04:05Z"


def test_tidy_removes_markup_from_broken_wikitext():
    broken = """{{የጦርነት መረጃ
| ጦርነት_ስም = የኮርያ ጦርነት
}}
የኮርያ ጦርነት በ'''1942''' ተጀመረ።<br> ቀጭኔ <i id="x">ዲስከቨሪ</i> እንደ [[ጋሞኛ፣ ጎፍኛ
ራባት (ርባጥ]] ከተማ ናት።
===፩ኛ የታሪክ ምርምር===
===============
McKinsey &amp; Company&nbsp;ውስጥ ሠራ። https://example.org/x?y=1 ተመልከት።
{| class="wikitable"
|-
! ተግባር
|}"""
    text = clean_wikitext(broken)
    assert text == (
        "የኮርያ ጦርነት በ1942 ተጀመረ። ቀጭኔ ዲስከቨሪ እንደ ጋሞኛ፣ ጎፍኛ\nራባት (ርባጥ ከተማ ናት።\n\n"
        "፩ኛ የታሪክ ምርምር\n\n"
        "McKinsey & Company ውስጥ ሠራ። ተመልከት።"
    )
    for leftover in ("{{", "}}", "[[", "]]", "|", "<", "'''", "==", "&nbsp;", "http"):
        assert leftover not in text


def test_tidy_drops_mid_line_heading_marks():
    assert clean_wikitext("የአማርኛ ምሳሌ ነው።==ትርጉም== ከመጠን ያለፈ ነው።") == (
        "የአማርኛ ምሳሌ ነው። ትርጉም ከመጠን ያለፈ ነው።"
    )


def test_tidy_drops_unclosed_known_tags_but_keeps_code():
    text = clean_wikitext("44. ሀኒባል መጅብሪ <br\n50. ሜሰን ግሪንዉድ\n\nየረስት Result<T, E> ዓይነት")
    assert text == "44. ሀኒባል መጅብሪ\n50. ሜሰን ግሪንዉድ\n\nየረስት Result<T, E> ዓይነት"


def test_heading_kept_when_a_subheading_with_content_follows():
    wikitext = (
        "መግቢያ።\n== ታሪክ ==\n=== ቅድመ ታሪክ ===\nጥናት።\n"
        "== ባዶ ==\n=== ንዑስ ===\n{{x}}\n== ኢኮኖሚ ==\nገበያ።\n== መጨረሻ =="
    )
    assert clean_wikitext(wikitext).split("\n\n") == [
        "መግቢያ።", "ታሪክ", "ቅድመ ታሪክ", "ጥናት።", "ኢኮኖሚ", "ገበያ።"
    ]  # fmt: skip
