"""Per-function disassembly, normalized for comparing two builds.

Only what moves when code is laid out at another address is normalized:
- the absolute address of a direct branch or call target (the target's
  symbol name and its offset inside that symbol are kept);
- rip-relative displacements. The referenced object is kept instead: a GOT
  slot is resolved through the binary's relocations to the symbol it holds,
  so an indirect call through the GOT still names its callee. Any other
  rip-relative reference is named by the sized symbol that contains it
  (`symbol+offset`, with LLVM's per-build hash removed from anonymous
  constant names). When no symbol covers the address, a load is named by
  the bytes it reads; an address taken with `lea` is not compared, since
  what it points at is usually a jump table or a location record whose
  entries are themselves addresses. objdump's own annotation names the
  nearest preceding label, whose offset moves with layout, so it is not used.

Immediates, stack and structure offsets, and every register stay as they
are, so two functions that differ only in a constant or a callee differ here.
The objdump comment is recognised by its `# <hex> <symbol>` shape, never by a
bare `#`, which also occurs inside demangled names such as `{closure#0}`.
"""
import bisect
import re
import subprocess

_COMMENT = re.compile(r"\s+#\s+(?:0x)?([0-9a-f]+)(?:\s+<(.*)>)?$")
_DIRECT = re.compile(r"^((?:j\w+|call|jmp)\s+)[0-9a-f]+ (<.*>)$")
_RIP = re.compile(r"\[rip\+0x[0-9a-f]+\]")
_ANON = re.compile(r"anon\.[0-9a-f]+\.\d+(?:\.llvm\.\d+)?")


def _run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def _symbols(path):
    """Address -> (demangled name, size) of every defined symbol."""
    syms = {}
    for line in _run("nm", "-C", "-S", "--defined-only", path).splitlines():
        m = re.match(r"^([0-9a-f]+) (?:([0-9a-f]+) )?\S (.*)$", line)
        if m:
            syms.setdefault(int(m[1], 16), (m[3], int(m[2] or "0", 16)))
    return syms


class _Image:
    """Symbol lookup and raw bytes by virtual address."""

    def __init__(self, path):
        self.syms = _symbols(path)
        self.starts = sorted(self.syms)
        self.data = open(path, "rb").read()
        self.sections = []
        for line in _run("readelf", "-SW", path).splitlines():
            m = re.search(r"\]\s+\S+\s+(PROGBITS)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", line)
            if m:
                self.sections.append((int(m[2], 16), int(m[3], 16), int(m[4], 16)))

    def name(self, addr):
        s = self.syms.get(addr)
        return s[0] if s else None

    def covering(self, addr):
        i = bisect.bisect_right(self.starts, addr) - 1
        if i >= 0:
            start = self.starts[i]
            name, size = self.syms[start]
            if start <= addr < start + size:
                return name if addr == start else f"{name}+{addr - start:#x}"
        return None

    def read(self, addr, n):
        for va, off, size in self.sections:
            if va <= addr and addr + n <= va + size:
                return self.data[off + addr - va : off + addr - va + n]
        return None


def _got(path, image):
    """GOT slot address -> the symbol the slot holds (RELATIVE or GLOB_DAT)."""
    slots = {}
    for line in _run("readelf", "-rW", path).splitlines():
        f = line.split()
        if len(f) < 3 or not re.fullmatch(r"[0-9a-f]+", f[0]):
            continue
        if f[2] == "R_X86_64_RELATIVE" and len(f) >= 4:
            target = image.name(int(f[3], 16))
            if target:
                slots[int(f[0], 16)] = target
        elif f[2] in ("R_X86_64_GLOB_DAT", "R_X86_64_JUMP_SLOT") and len(f) >= 5:
            slots[int(f[0], 16)] = f[4].split("@")[0]
    return slots


_WIDTH = {"BYTE": 1, "WORD": 2, "DWORD": 4, "QWORD": 8, "XMMWORD": 16, "YMMWORD": 32, "ZMMWORD": 64}


def _ref(addr, ins, got, image):
    w = re.search(r"\b(BYTE|WORD|DWORD|QWORD|XMMWORD|YMMWORD|ZMMWORD) PTR \[rip", ins)
    load = bool(w) and not ins.startswith("lea")
    # A relocated word names what a load or an indirect call reads from it;
    # an address taken with `lea` only points at the word.
    if load and addr in got:
        return "got:" + _ANON.sub("anon", got[addr])
    if image is None:
        return "?"
    named = image.covering(addr)
    if named:
        return _ANON.sub("anon", named)
    if not load:
        return "data"
    raw = image.read(addr, _WIDTH[w[1]])
    return "bytes:" + raw.hex() if raw is not None else "?"


def normalize(ins, got, image=None):
    """One instruction (Intel syntax, objdump text after the address)."""
    ref = None
    m = _COMMENT.search(ins)
    if m:
        ins = ins[: m.start()]
        ref = _ref(int(m.group(1), 16), ins, got, image)
    ins = _DIRECT.sub(lambda d: d[1] + _ANON.sub("anon", d[2]), ins)
    if _RIP.search(ins):
        ins = _RIP.sub("[rip+DISP]", ins)
        if ref:
            ins += " ; " + ref
    return ins.strip()


def funcs(path):
    """Demangled function name -> list of normalized instructions."""
    image = _Image(path)
    got = _got(path, image)
    out = _run("objdump", "-d", "--no-show-raw-insn", "-C", "-M", "intel", path)
    fs, name, body = {}, None, []
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
        if m:
            if name:
                fs[name] = body
            name, body = m.group(1), []
        elif name and "\t" in line:
            body.append(normalize(line.split("\t", 1)[1].strip(), got, image))
    if name:
        fs[name] = body
    return fs


if __name__ == "__main__":
    # Self-check: the cases that must stay distinct, and the ones that must not.
    got = {0x5F070: "ndarray::hpc::abakus::pm::rem_pm"}
    n = lambda s: normalize(s, got)
    assert n("mov eax,0x10") != n("mov eax,0x20"), "immediates are kept"
    assert n("mov eax,DWORD PTR [rsp+0x40]") != n("mov eax,DWORD PTR [rsp+0x48]"), "stack offsets are kept"
    assert n("call   1fc70 <a::f>") != n("call   1fc70 <a::g>"), "direct callees are kept"
    assert n("call   1fc70 <a::f>") == n("call   2fc70 <a::f>"), "direct target address is normalized"
    assert n("jne    1ddba <a::f+0x1a>") == n("jne    9ddba <a::f+0x1a>")
    assert n("call   QWORD PTR [rip+0x41362]        # 5f070 <_DYNAMIC+0x240>").endswith("rem_pm"), "GOT callee"
    assert n("call   1fc70 <x::lut_u8::{closure#0}>").endswith("{closure#0}>"), "a '#' in a name is not a comment"
    assert n("lea    rdx,[rip+0x1] # 72ed <x>") == n("lea    rdx,[rip+0x9] # 82ed <y>"), "displacement is normalized"
    print("asmnorm self-check: ok")
