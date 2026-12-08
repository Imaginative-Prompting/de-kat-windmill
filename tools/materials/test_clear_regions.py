"""tools/materials/clear_regions.py: the record holds together, and a cleared region keeps nothing of what it held."""
import numpy as np

import clear_regions as cr


def test_record_holds_together():
    assert cr.check_record(cr.load_record()) == []


def test_every_map_names_a_card_variant():
    for entry in cr.load_record():
        files = cr.files_of(entry)
        assert files["png_2k"]["basecolor"].startswith(entry["material"] + "/")


def picture(seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (cr.SIZE, cr.SIZE, 3), dtype=np.uint8)


REGION = {"what": "a test picture", "fill": "plane", "rects": [[100, 100, 300, 260]],
          "polys": [[[400, 400], [520, 410], [500, 520], [390, 500]]], "samples": [[60, 100, 95, 260], [100, 270, 300, 290]]}


def test_a_plane_fill_reads_nothing_inside_its_region():
    a, b = picture(1), picture(1)
    mask = cr.region_mask(REGION, a.shape[:2])
    b[mask] = picture(2)[mask]  # a different picture inside the region, the same surroundings
    assert np.array_equal(cr.clear_plane(a, REGION, 7), cr.clear_plane(b, REGION, 7))


def test_a_plane_fill_takes_the_color_of_its_samples():
    img = np.zeros((cr.SIZE, cr.SIZE, 3), np.uint8)
    img[...] = (180, 120, 60)
    img[100:260, 100:300] = (0, 0, 255)
    out = cr.clear_plane(img, REGION, 7)
    inside = out[cr.region_mask(REGION, img.shape[:2])].astype(float)
    assert np.abs(inside.mean(axis=0) - (180, 120, 60)).max() < 0.5


def test_inpainting_reads_nothing_inside_its_region():
    reg = {"what": "a test passer-by", "fill": "inpaint", "rects": [[500, 500, 512, 530]]}
    a = np.dstack([picture(3), np.full((cr.SIZE, cr.SIZE), 255, np.uint8)])
    b = a.copy()
    b[500:530, 500:512, :3] = 0
    assert np.array_equal(cr.clear_inpaint(a, reg), cr.clear_inpaint(b, reg))


def test_a_second_run_changes_nothing():
    entry = {"material": "test", "variant": "test", "regions": [REGION]}
    once, nm = cr.clear_map(entry, [entry], picture(4), picture(5))
    twice, nm2 = cr.clear_map(entry, [entry], once, nm)
    assert np.array_equal(once, twice) and np.array_equal(nm, nm2)
    assert (nm[cr.region_mask(REGION, nm.shape[:2])] == cr.FLAT_NORMAL).all()


def test_an_atlas_region_maps_back_into_its_source():
    atlas = {"material": "m", "variant": "atlas", "regions": [
        {"what": "top", "fill": "plane", "rects": [[8, 8, 1024, 512]], "samples": [[1030, 8, 1040, 512]]},
        {"what": "bottom", "fill": "plane", "rects": [[8, 1032, 2040, 2040]], "samples": [[0, 1028, 4, 1030]]}]}
    top = {"material": "m", "variant": "top", "from_atlas": {"variant": "atlas", "box": [8, 8, 2040, 1016]}}
    regs = cr.regions_of(top, [atlas, top])
    assert [r["what"] for r in regs] == ["top"]
    # 2048 px of source in 2032 x 1008 px of atlas: x scales by 2048/2032, y by 2048/1008.
    assert regs[0]["rects"] == [[0, 0, 1024, 1024]]


def test_a_sample_against_a_region_stays_clear_of_it_in_the_source():
    # 2048 px of source in 1008 px of atlas: an edge at atlas y 1050 falls inside source pixel 36.
    atlas = {"material": "m", "variant": "atlas", "regions": [
        {"what": "sign", "fill": "plane", "rects": [[24, 1050, 988, 1334]],
         "samples": [[24, 1046, 988, 1050], [24, 1334, 988, 1338], [20, 1050, 24, 1334], [988, 1050, 992, 1334]]}]}
    bottom = {"material": "m", "variant": "bottom", "from_atlas": {"variant": "atlas", "box": [8, 1032, 2040, 2040]}}
    reg = cr.regions_of(bottom, [atlas, bottom])[0]
    shape = (cr.SIZE, cr.SIZE)
    assert not (cr.region_mask(reg, shape) & cr.sample_mask(reg, shape)).any()
    assert cr.sample_mask(reg, shape).sum() > 0
