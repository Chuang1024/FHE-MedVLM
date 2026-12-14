"""Run one synthetic CKKS query across two local processes."""

import argparse
from multiprocessing import get_context

import numpy as np
import openfhe as fhe

from ckks import Evaluator, OUTPUT, ROTATIONS, TEXT, scatter
from model import inputs, reference, weights

BINARY = fhe.BINARY


def evaluate(pipe, width):
    with pipe:
        cc = fhe.DeserializeCryptoContextString(pipe.recv_bytes(), BINARY)
        fhe.DeserializeEvalMultKeyString(pipe.recv_bytes(), BINARY)
        fhe.DeserializeEvalAutomorphismKeyString(pipe.recv_bytes(), BINARY)
        data = [fhe.DeserializeCiphertextString(pipe.recv_bytes(), BINARY)
                for _ in range(12 + width)]
        result = Evaluator(cc).forward(weights(width), data[:12], data[12:])
        pipe.send_bytes(fhe.Serialize(result, BINARY))


def context():
    params = fhe.CCParamsCKKSRNS()
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    params.SetBatchSize(64)
    params.SetScalingModSize(45)
    params.SetFirstModSize(55)
    params.SetMultiplicativeDepth(20)
    cc = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        cc.Enable(feature)
    return cc


def query(pipe, width):
    w = weights(width)
    image = np.random.default_rng(11).uniform(-1, 1, (16, 16, 3))
    patches, text = inputs(w, image, [2, 7, 12])
    cc = context()
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalRotateKeyGen(keys.secretKey, ROTATIONS)

    tag = keys.secretKey.GetKeyTag()
    pipe.send_bytes(fhe.Serialize(cc, BINARY))
    pipe.send_bytes(fhe.SerializeEvalMultKeyString(BINARY, tag))
    pipe.send_bytes(fhe.SerializeEvalAutomorphismKeyString(BINARY, tag))

    for x in (patches, scatter(text, TEXT)):
        for col in x.T:
            pt = cc.MakeCKKSPackedPlaintext(col.copy())
            pipe.send_bytes(fhe.Serialize(cc.Encrypt(keys.publicKey, pt), BINARY))

    result = fhe.DeserializeCiphertextString(pipe.recv_bytes(), BINARY)
    plain = cc.Decrypt(keys.secretKey, result)
    plain.SetLength(64)
    actual = np.asarray(plain.GetRealPackedValue())
    expected = np.zeros(64)
    expected[OUTPUT] = reference(w, patches, text)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
    print(f"width={width} ring={cc.GetRingDimension()} max_error={abs(actual - expected).max():.3g}")


def run(width):
    ctx = get_context("spawn")
    client, server = ctx.Pipe()
    worker = ctx.Process(target=evaluate, args=(server, width))
    worker.start()
    server.close()
    try:
        with client:
            query(client, width)
    finally:
        worker.join()
    if worker.exitcode:
        raise RuntimeError(f"evaluator exited with code {worker.exitcode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(8, 16), default=8)
    run(parser.parse_args().width)
