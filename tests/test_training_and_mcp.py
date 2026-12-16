import xml.etree.ElementTree as ET

import pytest

from training.parse_xmp import parse_xmp_file

XMP = '''<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
 crs:Exposure2012="0.5" crs:Highlights2012="-30" crs:Shadows2012="40"
 crs:Temperature="5800" crs:Tint="10" crs:VignetteAmount="-20"/></rdf:RDF></x:xmpmeta>'''


def test_parse_xmp(tmp_path):
    p = tmp_path / "img.xmp"; p.write_text(XMP)
    ops = parse_xmp_file(p)
    kinds = [o["op"] for o in ops]
    assert "exposure" in kinds and "tone_curve" in kinds and "vignette" in kinds
    assert ops[0]["ev"] ==pytest.approx(0.5)


def test_mcp_server_builds():
    pytest.importorskip("fastmcp")
    from mcp_server.server import build_server
    assert build_server() is not None
