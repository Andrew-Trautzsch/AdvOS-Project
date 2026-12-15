"""Check lossless multilingual storage, including literal escape sequences."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ascii_records import encode_csv_row,decode_csv_row,read_csv,write_csv

class StorageTests(unittest.TestCase):
    def test_unicode_and_literal_escapes_are_distinct_and_lossless(self):
        text='English, '+chr(0x4e2d)+chr(0x6587)+'; literal '+r'\u4e2d'+'\n"quoted"'
        row={'model_answer':text,'correct':'True','prompt':'ASCII'}
        encoded=encode_csv_row(row)
        self.assertTrue(all(str(value).isascii() for value in encoded.values()))
        self.assertEqual(decode_csv_row(encoded),row)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'answers.csv';write_csv(path,[row])
            self.assertTrue(path.read_bytes().isascii())
            self.assertEqual(read_csv(path),[row])

    def test_existing_plain_csv_rows_are_supported(self):
        row={'model_answer':r'print("\u4e2d")','correct':'False'}
        self.assertEqual(decode_csv_row(row),row)

if __name__=='__main__':unittest.main()
