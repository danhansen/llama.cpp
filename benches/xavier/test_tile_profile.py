"""Check Q4 projection accounting on a synthetic Nsight Systems export."""
import sqlite3
import unittest

from tile_profile import summarize


class TileProfile(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            create table StringIds(id integer primary key, value text);
            create table NVTX_EVENTS(start, end, textId, text);
            create table CUPTI_ACTIVITY_KIND_KERNEL(
                contextId, streamId, start, end, shortName, demangledName,
                gridX, gridY, blockX, blockY, registersPerThread, graphNodeId);
            insert into NVTX_EVENTS values (100, 6000, 1, null);
            insert into StringIds values (1, 'generate'), (2, 'sm72_dense_pack'), (3, 'sm72_tile_q4'),
                (4, 'void sm72_dense_pack<(int)32>(const float4 *, sm72_dense_inputs *, int, int)'),
                (5, 'void sm72_tile_q4<4,5,15,1,1,0,-1>(...)'),
                (6, 'void sm72_tile_q4<4,5,15,1,1,0,-1,false>(...)'),
                (7, 'void sm72_tile_q4<4,5,15,1,1,0,-1,(bool)1>(...)'),
                (8, 'void sm72_dense_pack<256>(...)'),
                (9, 'sm72_pair_q4'), (10, 'void sm72_pair_q4<(int)2, (int)6, (int)0>(...)'),
                (11, 'void sm72_pair_q4<4,4,2>(...)'),
                (12, 'sm72_split_q4'), (13, 'void sm72_split_q4<13,2,1>(...)'),
                (14, 'void sm72_pair_q4<2,6,0,(bool)1>(...)'),
                (15, 'void sm72_tile_q4<4,5,15,1,1,0,-1,(bool)0,(bool)1>(...)'),
                (16, 'void sm72_tile_q4<4,5,15,1,1,0,-1,true,false>(...)'),
                (17, 'void sm72_tile_q4<4,5,15,1,1,0,-1,false,2>(...)'),
                (18, 'void sm72_split_q4<13,2,1,(bool)1>(...)'),
                (19, 'void sm72_split_q4<13,2,1,false>(...)');
        """)

    def kernel(self, start, end, symbol, stream=1, width=None, threads=32, graph=1):
        pack = symbol in (4, 8)
        name = None if symbol is None else (2 if pack else 3)
        x = width if width is not None else (16 if pack else 64)
        self.db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (1,?,?,?,?,?,?,?,?,?,?,?)",
                        (stream, start, end, name, symbol, x, 4 if pack else 1, threads, 4, 80, graph))

    def test_shared_pack(self):
        self.kernel(10, 20, 5)  # outside the interval
        self.kernel(200, 300, 4)
        self.kernel(400, 1400, 6)
        self.kernel(500, 700, 4, stream=2)
        self.kernel(800, 2000, 5, stream=2, graph=0)
        self.kernel(1600, 3000, 7)
        up, gate = summarize(self.db, "generate")
        self.assertEqual((up["inputs"], up["outputs"], up["launches"], up["in_graph"]), (4096, 4096, 2, 1))
        self.assertEqual(up["logical_GB"], 2 * 4096 * 4096 * 136 / 256 / 1e9)
        self.assertEqual(up["input_pack_ms"], .0003)
        self.assertEqual(gate["producer"], "up")
        self.assertEqual(gate["input_pack_ms"], 0)
        self.assertEqual(gate["median_delay_us"], .2)

    def test_column_flag(self):
        self.kernel(200, 300, 4)
        self.kernel(310, 500, 15)
        self.kernel(510, 700, 16)
        self.assertEqual({r["producer"] for r in summarize(self.db, "generate")}, {"pack", "up"})
        self.kernel(720, 850, 4)
        self.kernel(870, 990, 17)
        with self.assertRaisesRegex(ValueError, "column flag"):
            list(summarize(self.db, "generate"))

    def test_pair_and_split(self):
        for symbol, name, grid, warps, width, tables, producer in (
                (10, 9, 624, 2, 19968, 2, "pack_pair"),
                (14, 9, 624, 2, 19968, 2, "pack_pair"),
                (11, 9, 624, 4, 19968, 2, "pack_pair"),
                (18, 12, 16, 13, 256, 1, "pack_split"),
                (19, 12, 16, 13, 256, 1, "pack_split"),
                (13, 12, 16, 13, 256, 1, "pack_split")):
            with self.subTest(symbol=symbol):
                self.db.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL")
                self.kernel(200, 300, 4, width=26)
                self.db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (1,1,500,1500,?,?,?,1,32,?,80,1)",
                                (name, symbol, grid, warps))
                row, = summarize(self.db, "generate")
                self.assertEqual((row["outputs"], row["producer"]), (width, producer))
                self.assertEqual(row["logical_GB"], tables * width * 6656 * 136 / 256 / 1e9)
                self.assertEqual(row["input_pack_ms"], .0001)
                self.kernel(1600, 1700, 7, width=width//64)
                with self.assertRaises(ValueError):
                    list(summarize(self.db, "generate"))

    def specialization(self, name, args, warps=4, gy=1):
        self.db.execute("insert or replace into StringIds values (20,?), (21,?)",
                        (name, f"void {name}<{args}>(...)"))
        self.db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (1,1,900,1500,20,21,64,?,32,?,80,1)",
                        (gy, warps))

    def test_current_signatures(self):
        tile = "4,5,15,1,1,0,-1,(bool)0,(bool)0,(bool)0"
        for name, args, warps, outputs, producer in (
                ("sm72_tile_q4", tile, 4, 4096, "pack"),
                ("sm72_tile_q4", tile+",(bool)0", 4, 4096, "pack"),
                ("sm72_tile_q4", tile+",(bool)1", 4, 4096, "pack_stream"),
                ("sm72_split_q4", "13,2,1,false,false", 13, 1024, "pack_split"),
                ("sm72_pair_q4", "2,6,0,false,false", 2, 2048, "pack_pair")):
            with self.subTest(name=name, args=args):
                self.db.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL")
                self.kernel(200, 300, 4)
                self.specialization(name, args, warps)
                row, = summarize(self.db, "generate")
                self.assertEqual((row["outputs"], row["producer"]), (outputs, producer))
                self.assertEqual(row["input_pack_ms"], .0001)

    def test_current_gate(self):
        self.kernel(200, 300, 4)
        self.kernel(310, 800, 6)
        self.specialization("sm72_tile_q4", "4,5,15,1,1,0,-1,true,false,false,false")
        up, gate = summarize(self.db, "generate")
        self.assertEqual((up["producer"], gate["producer"]), ("pack", "up"))
        self.assertEqual(gate["input_pack_ms"], 0)

    def test_reject_partial_accounting(self):
        for name, args, gy in (
                ("sm72_tile_q4", "4,5,15,1,1,0,-1,false,false,true,false", 2),
                ("sm72_split_q4", "13,2,1,false,true", 2),
                ("sm72_pair_q4", "2,6,0,false,true", 2),
                ("sm72_n8_q4", "3,false,4,12", 1),
                ("sm72_m8_q4", "2,false,2,4,12", 1),
                ("sm72_multi_q4", "3,false", 1),
                ("sm72_mixed_q4", "48,false,4,16", 1),
                ("sm72_bounded_q4", "3,true,4", 1),
                ("capped_projection", "3,true,128", 1)):
            with self.subTest(name=name):
                self.db.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL")
                self.kernel(200, 300, 4)
                self.kernel(330, 540, 5)
                self.specialization(name, args, gy=gy)
                with self.assertRaisesRegex(ValueError, "unsupported " + name):
                    list(summarize(self.db, "generate"))

    def test_verification_shapes(self):
        for name, args, warps, gy, capacity, outputs, tables in (
                ("sm72_tile_q4", "4,5,15,1,1,0,-1,false,false,true,false", 4, 3, 48, 4096, 1),
                ("sm72_split_q4", "13,2,1,false,true", 13, 2, 32, 1024, 1),
                ("sm72_pair_q4", "2,6,0,false,true", 2, 2, 32, 2048, 2),
                ("sm72_n8_q4", "3,true,2,12", 2, 1, 24, 2048, 2),
                ("sm72_n8_q4", "1,false,2,16", 2, 1, 8, 4096, 1),
                ("sm72_m8_q4", "2,false,2,4,12", 4, 1, 64, 4096, 1),
                ("sm72_m8_q4", "2,true,2,2,12", 2, 1, 64, 1024, 2),
                ("sm72_multi_q4", "3,false", 4, 1, 48, 4096, 1),
                ("sm72_mixed_q4", "48,false,4,16", 4, 1, 48, 4096, 1),
                ("sm72_mixed_q4", "24,false,4,16", 4, 1, 24, 8192, 1),
                ("sm72_bounded_q4", "3,true,4", 4, 1, 48, 2048, 2)):
            with self.subTest(name=name, args=args):
                self.db.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL")
                self.kernel(200, 300, 4, width=26)
                panels = (capacity+15)//16
                self.db.execute("update CUPTI_ACTIVITY_KIND_KERNEL set gridY=?", (4*panels,))
                self.specialization(name, args, warps, gy)
                row, = summarize(self.db, "generate", verification=True)
                self.assertEqual((row["outputs"], row["inputs"], row["column_capacity"]), (outputs, 6656, capacity))
                self.assertEqual((row["kernel"], row["input_panels"], row["grid_y"]), (name, panels, gy))
                logical_bytes = outputs * 6656 * 136 // 256 * tables
                self.assertEqual(row["logical_GB"], logical_bytes / 1e9)
                self.assertEqual(row["grid_table_GB"], gy * logical_bytes / 1e9)
                self.assertEqual(row["input_pack_ms"], .0001)
                self.assertEqual(row["tile_ms"], .0006)

    def test_reject_verification_mismatch(self):
        for name, args, warps, gy in (
                ("sm72_mixed_q4", "48,false,4,16", 4, 1),  # missing panels
                ("sm72_multi_q4", "2,true", 2, 1),        # wrong block
                ("sm72_bounded_q4", "3,true,4", 4, 2),   # repeated grid
                ("sm72_m8_q4", "1,false,1,4,12", 4, 1),  # unsupported half
                ("sm72_n8_q4", "1,2,2,12", 2, 1),       # bad pair flag
                ("sm72_n8_q4", "1,false,2,13", 2, 1),   # fractional bound
                ("sm72_n8_q4", "1,false,4,12", 2, 1),   # wrong warp count
                ("sm72_tile_q4", "4,5,15,1,1,0,-1,false,true,true,false", 4, 2),
                ("sm72_pair_q4", "2,6,0,false,false", 2, 2)):
            with self.subTest(name=name, args=args):
                self.db.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL")
                self.kernel(200, 300, 4)
                self.specialization(name, args, warps, gy)
                with self.assertRaises(ValueError):
                    list(summarize(self.db, "generate", verification=True))

    def test_invalid_sequence(self):
        for reason in ("unresolved", "threads", "group", "duration", "gate"):
            with self.subTest(reason=reason):
                self.db.execute("delete from CUPTI_ACTIVITY_KIND_KERNEL")
                self.kernel(200, 300, 8 if reason == "group" else 4, threads=16 if reason == "threads" else 32)
                if reason == "unresolved":
                    self.kernel(310, 320, None)
                self.kernel(400, 400 if reason == "duration" else 500, 6)
                if reason == "gate":
                    self.kernel(600, 700, 7, width=1)
                with self.assertRaises(ValueError):
                    list(summarize(self.db, "generate"))


if __name__ == "__main__":
    unittest.main()
