"""Negative tests for the RAM loader. Run after building both targets. No device opened."""
import struct
import unittest
from run_ram import HERE, TARGETS, verify_elf

class TestImage(unittest.TestCase):
    def setUp(self):
        self.raw=bytearray((HERE/"target"/TARGETS["hard"]/"release"/"s31-bench").read_bytes())
        self.ph=struct.unpack_from("<I",self.raw,28)[0]

    def test_valid_and_swapped_abi(self):
        self.assertEqual(verify_elf(self.raw,"hard")[0],0x2f004000)
        with self.assertRaises(ValueError):
            verify_elf(self.raw,"soft")

    def test_address_bounds(self):
        for offset,value in ((24,0),(self.ph+8,0x42000000),(self.ph+12,0x42000000),
                             (self.ph+20,240*1024),(self.ph+24,4),(self.ph+4,len(self.raw))):
            with self.subTest(field=offset):
                buf=self.raw[:]
                struct.pack_into("<I",buf,offset,value)
                with self.assertRaises(ValueError):
                    verify_elf(buf,"hard")

    def test_overlap(self):
        struct.pack_into("<II",self.raw,self.ph+32+8,0x2f004000,0x2f004000)
        with self.assertRaises(ValueError):
            verify_elf(self.raw,"hard")

if __name__=="__main__":
    unittest.main()
