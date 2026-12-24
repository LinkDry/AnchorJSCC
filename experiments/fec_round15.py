"""Rate-1/2 WLAN QC-LDPC, Gray 16-QAM and a length + CRC32 frame envelope."""
import hashlib
import math
import re
import zlib

import numpy as np
import torch

from anchorjscc.channel import normalize

SOURCE = 'https://raw.githubusercontent.com/tavildar/LDPC/master/LdpcC/WiFiLDPC.h'
SHA = 'b2a6e22dce37ab57c883503f7078feb16fcc8e5dc029efc7bc596c10de196934'
Z, INFO, SYMBOLS = 81, 972, 486


def capacity(count):
    return count // SYMBOLS * INFO // 8 - 6


def envelope(payload, count):
    if len(payload) > capacity(count):
        raise ValueError('Frame over budget')
    data = len(payload).to_bytes(2, 'big') + payload
    return (data + zlib.crc32(data).to_bytes(4, 'big')).ljust(capacity(count)+6, b'\0')


def valid(data):
    stop = int.from_bytes(data[:2], 'big') + 2
    return stop+4 <= len(data) and zlib.crc32(data[:stop]).to_bytes(4, 'big') == data[stop:stop+4]


class WLAN:
    def __init__(self, file, device):
        content = file.read_bytes()
        if hashlib.sha256(content).hexdigest() != SHA:
            raise ValueError('Unexpected matrix file')
        body = content.decode().split('H_1944_1_2[12][24] = {')[1].split('};')[0]
        self.base = np.array(list(map(int, re.findall(r'-?\d+', body)))).reshape(12, 24)
        indices = []
        for row in self.base:
            edges = [col*Z+(np.arange(Z)+shift)%Z for col, shift in enumerate(row) if shift >= 0]
            indices.append(np.stack(edges, axis=1))
        padded = [np.pad(group, ((0, 0), (0, 8-group.shape[1])), constant_values=2*INFO) for group in indices]
        self.edges = torch.as_tensor(np.vstack(padded), device=device, dtype=torch.long)

    def encode(self, bits):
        data = bits.reshape(-1, 12, Z)
        sums = []
        for row in self.base:
            terms = [data[:, col].roll(-int(shift), -1) for col, shift in enumerate(row[:12]) if shift >= 0]
            sums.append(sum(terms) % 2)
        parity = [sum(sums) % 2]
        for index in range(11):
            value = sums[index]
            if index:
                value = value ^ parity[index]
            if self.base[index, 12] >= 0:
                value = value ^ parity[0].roll(-int(self.base[index, 12]), -1)
            parity.append(value)
        words = torch.cat([data.flatten(1), torch.cat(parity, 1)], 1)
        if (torch.nn.functional.pad(words, (0, 1))[:, self.edges].sum(-1) % 2).any():
            raise ValueError('Invalid LDPC codeword')
        return words

    def decode(self, llr, iterations=20):
        llr = torch.nn.functional.pad(llr, (0, 1), value=1e8)
        posterior = llr
        message = 0.
        edges = self.edges.flatten()[None].expand(len(llr), -1)
        for _ in range(iterations):
            extrinsic = posterior[:, self.edges]-message
            signs = torch.where(extrinsic < 0, -1., 1.)
            magnitude = extrinsic.abs()
            pair = magnitude.topk(2, largest=False).values
            other = torch.where(magnitude == pair[..., :1], pair[..., 1:], pair[..., :1])
            message = .8 * other * signs.prod(-1, keepdim=True) * signs
            message.masked_fill_(self.edges == 2*INFO, 0.)
            posterior = llr.scatter_add(1, edges, message.flatten(1))
            if not ((posterior[:, self.edges] < 0).sum(-1) % 2).any():
                break
        return (posterior[:, :INFO] < 0).byte()

    def modulate(self, packets, count, start):
        blocks = count // SYMBOLS
        packed = np.vstack([np.frombuffer(envelope(packet, count), np.uint8) for packet in packets])
        bits = np.unpackbits(packed, axis=1)
        bits = np.pad(bits, ((0, 0), (0, blocks*INFO-bits.shape[1])))
        whitening = np.stack([np.random.default_rng(81500+start+index).integers(
            0, 2, blocks*INFO, dtype=np.uint8) for index in range(len(bits))])
        data = torch.from_numpy(bits ^ whitening).to(self.edges.device)
        code = self.encode(data).reshape(len(bits), -1, 2, 2).float()
        signal = (1-2*code[..., 0])*(3-2*code[..., 1])/math.sqrt(10)
        padding = signal.new_full((len(bits), count % SYMBOLS, 2), 1/math.sqrt(2))
        return normalize(torch.cat([signal, padding], 1)), data, whitening

    def demodulate(self, received, snr, data, whitening):
        length = received.size(1)//SYMBOLS * SYMBOLS
        samples = received[:, :length]*math.sqrt(10)
        outer = (samples.abs()-3).square()
        inner = (samples.abs()-1).square()
        sign = samples.sign()*((samples.abs()+1).square()-torch.minimum(inner, outer))
        llr = torch.stack([sign, inner-outer], -1)*10**(snr/10-1)
        info = self.decode(llr.reshape(-1, 2*INFO)).reshape_as(data)
        errors = (info != data).reshape(len(data), -1, INFO).any(-1).sum(-1).cpu().numpy()
        raw = np.packbits(info.cpu().numpy() ^ whitening, axis=1)
        accepted = np.array([valid(row[:length*2//8].tobytes()) for row in raw])
        if (accepted & (errors > 0)).any():
            raise ValueError('CRC accepted a corrupted block; inspect before replay')
        return accepted, errors
