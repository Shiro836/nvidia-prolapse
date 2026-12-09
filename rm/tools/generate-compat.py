#!/usr/bin/env python3
"""Generate exact-tag RM wire metadata from independent public C probe artifacts.
No driver loads, runtime probes, branch interpolation, or header guesses.
"""
import hashlib, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from build_common import ROOT  # noqa: E402
NATIVE = ROOT / "rm"
SOURCES={}; layouts={}; versions={}; files=[]

def parse(path):
 raw=path.read_bytes(); files.append({'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(raw).hexdigest()})
 sizes={}; fields={}; constants={}
 for line in raw.decode().splitlines():
  name,value=line.split('\t',1)
  if value.startswith('MISSING'):continue
  if value.startswith('size='):sizes[name]=int(value.split()[0][5:]);fields[name]=[]
  elif value.startswith('off='):
   parent,field=name.split('.',1)
   if parent in fields:fields[parent].append((field,int(value.split()[0][4:]),int(value.split()[1][4:])))
  elif value.startswith('0x'):constants[name]=int(value,16)
 nested={'nv_ioctl_card_info_t.pci_info':'nv_pci_info_t','nv_ioctl_nvos33_parameters_with_fd.params':'NVOS33_PARAMETERS'}
 for name,ff in fields.items():
  for field,off,length in ff:
   if field=='grRouteInfo':nested[name+'.'+field]='NV2080_CTRL_GR_ROUTE_INFO'
   if name=='NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS' and field in ['instanceMem','userdMem','ramfcMem','mthdbufMem','errorNotifierMem','eccErrorNotifierMem']:
    nested[name+'.'+field]='NV_MEMORY_DESC_PARAMS'
 def flatten(name):
  out=[]
  for f,o,n in fields[name]:
   child=nested.get(name+'.'+f)
   if child and child in fields:
    out.extend((f+'.'+cf,o+co,cn) for cf,co,cn in flatten(child))
   else:out.append((f,o,n))
  return out
 shapes={name:(sizes[name],tuple(flatten(name))) for name in sizes}
 return shapes,constants

paths={}
for d in sorted((ROOT/'build/nv-km-archive/analysis/probe').iterdir()):
 p=d/'closed/probe-m64.tsv'
 if p.exists():paths.setdefault(d.name,[]).append(p)
for d in sorted((ROOT/'build/rm-abi-stability/ranges/probe').iterdir()):
 p=d/'probe-m64.tsv'
 if p.exists():paths.setdefault(d.name,[]).append(p)
for tag,pp in paths.items():
 result=None
 for p in pp:
  a=parse(p); b=parse(p.with_name('probe-m32.tsv'))
  assert a==b,(p,'wire m32/m64 mismatch')
  if result is not None:
   for index in [0,1]:
    assert all(result[index][k]==a[index][k] for k in set(result[index]) & set(a[index])),(tag,'closed/open overlapping public probe mismatch')
  result=a
 versions[tag]=result
# Additional lifecycle contracts are independently compiled against each public
# tag. Never fill missing old releases with another tag's layout.
census=sorted(p.name for p in (ROOT/'build/rm-abi-stability/ranges/probe').iterdir() if (p/'probe-m64.tsv').exists())
additional=[]
for family in ['lifecycle','static-bar1','zcull','video','subcontext']:
 directories=sorted(p for p in (ROOT/'build/rm-abi-stability'/family).iterdir() if p.is_dir())
 assert [p.name for p in directories]==census,(family,'incomplete public tag census')
 additional.extend(directories)
for directory in additional:
 tag=directory.name
 if tag not in versions:continue
 extra=parse(directory/'probe-m64.tsv')
 assert extra==parse(directory/'probe-m32.tsv'),(tag,directory.parent.name,'m32/m64 mismatch')
 original=versions[tag]
 for index in [0,1]:
  assert all(original[index][k]==extra[index][k] for k in set(original[index]) & set(extra[index])),(tag,directory.parent.name,'overlap mismatch')
 versions[tag]=tuple({**old,**new} for old,new in zip(original,extra))
 provenance=directory/'provenance.json'
 files.append({'path':str(provenance.relative_to(ROOT)),'sha256':hashlib.sha256(provenance.read_bytes()).hexdigest()})
for measured in sorted((NATIVE/'tools/profiles').glob('*/probe.tsv')):
 tag=measured.parent.name
 table=parse(measured)
 if tag in versions and versions[tag]!=table:
  raise ValueError(f'{tag}: checked-in profile disagrees with the public archive')
 versions[tag]=table
 meta=measured.with_name('meta.json')
 if meta.exists():
  files.append({'path':str(meta.relative_to(ROOT)),'sha256':hashlib.sha256(meta.read_bytes()).hexdigest()})
ref_shapes,ref_constants=versions['615.71.09']
# Keep all measured structures/constants, including DRM for callers' strict checks.
MIN_SUPPORTED_MAJOR = 535
def version_sort_key(tag):
 return tuple(int(p) for p in tag.split('.'))
supported = {t: v for t, v in versions.items() if int(t.split('.', 1)[0]) >= MIN_SUPPORTED_MAJOR}
all_shapes=[];shape_ids={};profiles=[];profile_ids={};tags=[]
for tag,(shapes,consts) in sorted(supported.items(), key=lambda kv: version_sort_key(kv[0])):
 entries=[]
 for name,(size,ff) in sorted(shapes.items()):
  k=(name,size,ff)
  if k not in shape_ids:shape_ids[k]=len(all_shapes);all_shapes.append(k)
  entries.append((name,shape_ids[k]))
 profile=(tuple(entries),tuple(sorted(consts.items())))
 if profile not in profile_ids:profile_ids[profile]=len(profiles);profiles.append(profile)
 tags.append((tag,profile_ids[profile]))
by_major = {}
for tag, pid in tags:
 by_major.setdefault(int(tag.split('.', 1)[0]), []).append((tag, pid))
major_branches = []; overrides = []
for major in sorted(by_major):
 entries = sorted(by_major[major], key=lambda kv: version_sort_key(kv[0]))
 counts = {}; latest_key = {}
 for tag, pid in entries:
  counts[pid] = counts.get(pid, 0) + 1
  latest_key[pid] = version_sort_key(tag)
 branch_pid = max(counts, key=lambda pid: (counts[pid], latest_key[pid]))
 major_branches.append((major, branch_pid))
 for tag, pid in entries:
  if pid != branch_pid:
   overrides.append((tag, pid))
max_major = major_branches[-1][0]
latest_pid = dict(major_branches)[max_major]
def q(x):return json.dumps(x)
lines=['// SPDX-License-Identifier: MIT', '// Generated by rm/tools/driver-profile.py and rm/tools/generate-compat.py.', '// m32 and m64 sizes/field offsets/constants cross-checked for every input.', 'use super::{Field, Layout, Profile};']
for i,(name,size,ff) in enumerate(all_shapes):
 lines.append(f'static L{i}: Layout = Layout {{ name: {q(name)}, size: {size}, fields: &[')
 lines.extend(f'Field {{ name: {q(f)}, offset: {o}, len: {n} }},' for f,o,n in ff)
 lines.append('] };')
for i,(entries,cc) in enumerate(profiles):
 lines.append(f'static P{i}: Profile = Profile {{ layouts: &[')
 lines.extend(f'({q(n)}, &L{s}),' for n,s in entries);lines.append('], constants: &[')
 lines.extend(f'({q(n)}, {v}),' for n,v in cc);lines.append('] };')
lines.append(f'pub(super) const MIN_SUPPORTED_MAJOR: u32 = {MIN_SUPPORTED_MAJOR};')
lines.append(f'pub(super) const MAX_KNOWN_MAJOR: u32 = {max_major};')
lines.append('pub(super) static MAJOR_BRANCHES: &[(u32, &Profile)] = &[')
lines.extend(f'({m}, &P{p}),' for m,p in major_branches);lines.append('];')
lines.append('pub(super) static OVERRIDES: &[(&str, &Profile)] = &[')
lines.extend(f'({q(t)}, &P{p}),' for t,p in overrides);lines.append('];')
lines.append('pub(super) static CANONICAL: &Profile = &P'+str(dict(tags)['615.71.09'])+';')
lines.append(f'pub(super) static LATEST: &Profile = &P{latest_pid};')
lines.append('#[cfg(any(test, feature = "diagnostics"))]')
lines.append('pub(super) static MEASURED_VERSIONS: &[(&str, &Profile)] = &[')
lines.extend(f'({q(t)}, &P{i}),' for t,i in tags);lines.append('];')
(NATIVE/'src/compat_data.rs').write_text('\n'.join(lines)+'\n')
tag_re = re.compile(r'^build/(?:nv-km-archive/analysis/probe|rm-abi-stability/ranges/probe|rm-abi-stability/[^/]+)/([^/]+)/')
kept_files = [f for f in files if not (m := tag_re.match(f['path'])) or int(m.group(1).split('.', 1)[0]) >= MIN_SUPPORTED_MAJOR]
(NATIVE/'tools/compat-provenance.json').write_text(json.dumps({'sources':kept_files,'exact_tags':len(tags),'major_branches':len(major_branches),'overrides':len(overrides),'profiles':len(profiles),'layouts':len(all_shapes),'authority':'Independent C public-header probes, m32/m64. No closed-core semantics inferred. No pre515 missing struct inferred.'},indent=1)+'\n')
print(len(tags),'exact tags;',len(major_branches),'major branches;',len(overrides),'overrides;',len(profiles),'profiles;',len(all_shapes),'layouts;',len(kept_files),'C probe files')
