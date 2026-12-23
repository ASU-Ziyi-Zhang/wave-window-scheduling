import json, sys
def iter_objs(path, chunk=1<<26):
    dec = json.JSONDecoder()
    with open(path, 'r') as f:
        buf = f.read(chunk); i = buf.index('[') + 1
        while True:
            # skip whitespace and commas
            while True:
                while i < len(buf) and buf[i] in ' \r\n\t,': i += 1
                if i < len(buf): break
                more = f.read(chunk)
                if not more: return
                buf = more; i = 0
            if buf[i] == ']': return
            while True:
                try:
                    obj, j = dec.raw_decode(buf, i); break
                except json.JSONDecodeError:
                    more = f.read(chunk)
                    if not more: raise
                    buf = buf[i:] + more; i = 0
            yield obj; i = j
