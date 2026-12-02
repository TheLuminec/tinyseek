from tinyseek.deploy.page_preview import frame_meta, page_html


def test_page_is_extracted_from_the_firmware_header():
    html = page_html()
    assert html.lstrip().startswith("<!doctype html>") and html.rstrip().endswith("</html>")
    # the three endpoints the firmware serves, and nothing loaded from another host
    for endpoint in ("/frame.jpg?have=", "/status.json", "/prompt?name="):
        assert endpoint in html
    assert "http://" not in html and "https://" not in html
    assert ')HTML"' not in html  # would end the C++ raw string early


def test_frame_meta_has_the_fields_the_page_reads():
    row = {"t": {"cap": 1.0, "dec": 400.0, "pre": 200.0, "inf": 600.0, "post": 1.0},
           "dets": [{"s": 0.6, "x": 1, "y": 2, "w": 3, "h": 4, "c": 0}, {"s": 0.07, "x": 0, "y": 0, "w": 1, "h": 1, "c": 0}]}
    meta = frame_meta(5, "backpack", 0.35, row, 1300.0)
    assert meta["hit"] is True and meta["ndet"] == 2
    assert [d["s"] for d in meta["dets"]] == [0.6]  # below print_min_score is not sent
    assert meta["t"]["period"] == 1300.0 and meta["t"]["lat"] == 1202.0
    assert frame_meta(1, "cup", 0.3, None, 1000.0)["hit"] is False
