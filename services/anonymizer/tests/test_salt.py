import tempfile
import unittest
from pathlib import Path

from fasopulse_anonymizer.salt import SaltError, load_salt, salt_fingerprint

from . import SALT


class SaltTests(unittest.TestCase):
    def test_env_var_first(self):
        self.assertEqual(load_salt("absent.env", {"ANONYMIZATION_SALT": SALT}), SALT)

    def test_dotenv(self):
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / ".env"
            env.write_text(f'# commentaire\nAPI_KEY=x\nANONYMIZATION_SALT="{SALT}"\n', encoding="utf-8")
            self.assertEqual(load_salt(env, {}), SALT)

    def test_rejects(self):
        for bad in ["", "court", "changez-moi-sel-factice-32-caracteres", "Changez-Moi-0123456789abcdef"]:
            with self.assertRaises(SaltError):
                load_salt("absent.env", {"ANONYMIZATION_SALT": bad})

    def test_message_explains_and_hides_salt(self):
        with self.assertRaises(SaltError) as ctx:
            load_salt("absent.env", {"ANONYMIZATION_SALT": "court"})
        self.assertIn("secrets.token_hex", str(ctx.exception))
        self.assertNotIn("court", str(ctx.exception).split(";")[0].replace("trop court", ""))

    def test_fingerprint(self):
        self.assertEqual(salt_fingerprint(SALT), salt_fingerprint(SALT))
        self.assertNotEqual(salt_fingerprint(SALT), salt_fingerprint(SALT + "x"))
        self.assertEqual(len(salt_fingerprint(SALT)), 8)
        self.assertNotIn(SALT[:8], salt_fingerprint(SALT))


if __name__ == "__main__":
    unittest.main()
