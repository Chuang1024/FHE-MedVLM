"""Only byte frames and public evaluation material cross the process boundary."""
from pathlib import Path

import numpy as np

from .coefficients import decode
from .projection import STEPS, STRIDE


class OpenClient:
    """Linux CPU cross-check with the project's existing OpenFHE wheel."""
    def __init__(self, conn, work):
        import openfhe as fhe
        params = fhe.CCParamsCKKSRNS()
        params.SetSecurityLevel(fhe.HEStd_128_classic)
        params.SetBatchSize(4096)
        params.SetScalingModSize(45)
        params.SetFirstModSize(55)
        params.SetMultiplicativeDepth(1)
        self.cc = cc = fhe.GenCryptoContext(params)
        for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
            cc.Enable(feature)
        self.slots = 4096
        self.keys = cc.KeyGen()
        cc.EvalRotateKeyGen(self.keys.secretKey, STEPS)
        conn.send_bytes(fhe.Serialize(cc, fhe.BINARY))
        conn.send_bytes(fhe.SerializeEvalAutomorphismKeyString(
            fhe.BINARY, self.keys.secretKey.GetKeyTag()))

    def encrypt(self, x):
        import openfhe as fhe
        pt = self.cc.MakeCKKSPackedPlaintext(x)
        return fhe.Serialize(self.cc.Encrypt(self.keys.publicKey, pt), fhe.BINARY)

    def decrypt(self, data):
        import openfhe as fhe
        ct = fhe.DeserializeCiphertextString(data, fhe.BINARY)
        pt = self.cc.Decrypt(self.keys.secretKey, ct)
        pt.SetLength(self.slots)
        return np.array(pt.GetRealPackedValue())


class OpenServer:
    slots = 4096

    def __init__(self, conn, work):
        import openfhe as fhe
        self.cc = fhe.DeserializeCryptoContextString(conn.recv_bytes(), fhe.BINARY)
        fhe.DeserializeEvalAutomorphismKeyString(conn.recv_bytes(), fhe.BINARY)

    def load(self, data):
        import openfhe as fhe
        return fhe.DeserializeCiphertextString(data, fhe.BINARY)

    def project(self, cts, tile, bias, coeff):
        import openfhe as fhe
        cc = self.cc
        # OpenFHE Python consumes slots, so reconstruct the quantized slots
        # here. This deliberately does not benchmark GPU coefficient loading.
        rows = decode(tile).real if coeff else tile
        y = None
        for ct, row in zip(cts, rows, strict=True):
            product = cc.EvalMult(ct, cc.MakeCKKSPackedPlaintext(row))
            y = product if y is None else cc.EvalAdd(y, product)
        for step in STEPS:
            y = cc.EvalAdd(y, cc.EvalRotate(y, step))
        if bias is not None:
            y = cc.EvalAdd(y, cc.MakeCKKSPackedPlaintext(
                bias, y.GetNoiseScaleDeg(), y.GetLevel()))
        return fhe.Serialize(y, fhe.BINARY)

    def close(self):
        pass


def perseus_setup():
    from perseus import _pc
    cfg = _pc.Config.preset('n32_gpt2_decode')
    keys = _pc.KeySource.generate(STEPS)
    return cfg, keys, dict(pool=32, pt_slots=8)


class PerseusClient:
    """Generate only the evaluation bundle required by the local fixed circuit."""
    def __init__(self, conn, work):
        from perseus import _pc
        cfg, keys, kwargs = perseus_setup()
        spec = _pc.Session.key_manifest(cfg, keys, **kwargs)
        self.client = _pc.Client(_pc.ClientSecret.generate(), chain='n32', complex=True)
        self.slots = self.client.slots
        self.client.keygen(spec, Path(work) / 'eval.pckb', threads=4)
        conn.send_bytes(b'bundle-ready')

    def encrypt(self, x):
        return self.client.encrypt(x.astype(np.complex128), 0)

    def decrypt(self, data):
        return self.client.decrypt(data)[0]


class PerseusServer:
    def __init__(self, conn, work):
        from perseus import _pc
        cfg, keys, kwargs = perseus_setup()
        if conn.recv_bytes() != b'bundle-ready':
            raise ValueError('missing key bundle')
        self.session = _pc.Session.from_bundle(
            cfg, keys, Path(work) / 'eval.pckb', **kwargs).complete_setup()
        self.fhe = self.session.fhe
        self.slots = self.fhe.slots

    def load(self, data):
        from perseus import _pc
        return _pc.import_ct(self.session, data)

    def project(self, cts, tile, bias, coeff):
        from perseus import _pc
        if coeff:
            # Rust's eager API accepts normalized coefficient rows. The
            # empty tags argument is unused in this pinned implementation.
            t = self.fhe.mult_coeff_sum(cts, tile, [])
        elif len(cts) == 1:
            t = self.fhe.mult_pt(cts[0], tile[0])
        else:
            t = self.fhe.mult_pt_sum(cts, tile)
        y = self.fhe.rotate_and_sum(t, 1, STRIDE)
        if bias is not None:
            y = self.fhe.add_pt(y, bias)
        return _pc.export_ct(self.session, y)

    def close(self):
        self.session.close()
