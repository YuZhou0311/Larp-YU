"""Build the opt-in v1 foliage files, from local inputs and the installed SDK.

Usage: python build.py <cache/pipelines/created-shaders.bin> <new-output-directory>
The output must be outside this checkout. No game data is added to the tree.
Run on Windows in a developer environment with the checked-in Rust toolchain.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

repo = Path(__file__).resolve().parents[2]
src = repo / 'shaders/replace'
dxc = Path(os.environ.get('DXC', r'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe'))
fields=[('pos','xyzw'),('tc0','xy'),('tc1','xyz'),('col3','x'),('tc11','xyz'),('tc2','xyz'),('tc3','xyz'),('tc4','xyz'),('tc5',''),('isFrontFace','x'),('col1','xyzw'),('tc6','xyw')]
xyzw='xyzw'
orig={(i,xyzw.index(c)):name+'.'+c for i,(name,mask) in enumerate(fields) for c in mask}
floats=[v for v in orig.values() if not v.startswith(('pos.','isFrontFace.'))]
assert len(floats)==25
# Keep the two input groups with different dx.precise metadata in separate rows.
precise=[v for v in floats if v.split('.')[0] in ('tc0','tc11')]
ordinary=[v for v in floats if v not in precise]
assert len(precise)==5
floats=precise[:4]+ordinary+precise[4:]
packed={(0,i):'pos.'+c for i,c in enumerate(xyzw)}
packed.update({(1+j//4,j%4):v for j,v in enumerate(floats)})
packed[8,0]='isFrontFace.x'
assert set(orig.values())==set(packed.values())
def compact(text):
    params='\n'.join(f'    float4 slot{i} : TEXCOORD{i};' for i in range(6))+'\n    float slot6 : TEXCOORD6;'
    assign=['    input.pos = p.pos;','    input.isFrontFace = p.face;']
    for i,field in enumerate(floats):
        left=field if not field.startswith('col3.') else 'col3'
        right='p.slot'+str(i//4)+('.'+xyzw[i%4] if i<24 else '')
        assign.append('    input.'+left+' = '+right+';')
    old='PSOutput main(PSInput input)\n{'
    assert text.count(old)==1
    return text.replace(old,'struct CompactInput {\n    float4 pos : SV_Position;\n'+params+'\n    bool face : SV_IsFrontFace;\n};\nPSOutput main(CompactInput p)\n{\n    PSInput input = (PSInput)0;\n'+'\n'.join(assign))
def compile_one(file,heap):
    out=file.with_suffix('.dxil')
    def cmd(*args):
        v=subprocess.run([str(dxc),*map(str,args)],check=False,capture_output=True,creationflags=0x8000000)
        if v.returncode:raise RuntimeError(v.stderr.decode(errors='replace')[:900])
        return v.stdout.decode(errors='replace')
    cmd('-nologo','-T','ps_6_6','-E','main','-HV','2021','-O3','-Qstrip_reflect','-Qstrip_debug',f'-DLARP_VIEW_HEAP_SIZE={heap}u','-I',src,file,'-Fo',out)
    return out.read_bytes(),cmd('-dumpbin',out)

def instrument(sandbox):
    def change(s,a,b):
        if s.count(a)!=1:raise ValueError(a[:40])
        return s.replace(a,b)
    # New element IDs and columns, keyed by raw export id and relative component.
    ids=[(i,n) for i,(n,_) in enumerate(fields) if n!='isFrontFace']
    link={(j,c):k for j,(i,n) in enumerate(ids) for c in range(4) if (v:=orig.get((i,c))) and (k:=next((t for t,y in packed.items() if y==v),None))}
    assert len(link)==29 and len(set(link.values()))==29
    schema=[]
    for j,(i,n) in enumerate(ids):
        semantic='SV_Position' if n=='pos' else 'COLOR' if n.startswith('col') else 'TEXCOORD'
        index=int(re.sub('[^0-9]','',n) or '0')
        width=[4,4,3,1,3,3,3,3,1,4,4][j]
        schema.append(f'("{semantic}",{index},{3 if j==0 else 0},{5 if j==8 else 9},{4 if j==0 else 1 if j==8 else 2},Some({j-int(j>=3)}),{3 if j==3 else 0},{width},{(1<<width)-1},false)')
    finish="""
        let expected = ["""+','.join(schema)+"""];
        assert!(self.s.prims.is_empty());
        let old = &self.s.outputs;
        let actual: Vec<_> = old.iter().map(|o|(o.name.as_str(),o.index,o.kind,o.comp,o.interp,o.row,o.col,o.cols,o.usage,o.half)).collect();
        assert_eq!(actual,expected);
        let mut compact=vec![old[0].clone()];
        for i in 0..7 {
            let mut row=old[1].clone();
            row.index=i;
            row.row=Some(i+1);
            row.cols=if i==6 {1} else {4};
            row.usage=(1<<row.cols)-1;
            compact.push(row);
        }
        self.s.outputs=compact;
    """
    remap="""
    // Run after the normal optimization passes, so that only the transfer changes.
    impl Module {
        pub fn pack_linked_outputs(&mut self) {
            let mut count=0;
            for b in 0..self.blocks.len() {
                let mut keep=Vec::new();
                for i in std::mem::take(&mut self.blocks[b].body) {
                    if let Op::Call(f,args)=&self.insts[i as usize].op {
                        let name=&self.funcs[*f as usize].name;
                        if name.starts_with("dx.op.storeVertexOutput.") {
                            count+=1;
                            assert_eq!(self.int_value(args[2]),Some(0));
                            let (id,col):(u32,u8)=match (self.int_value(args[1]).unwrap(),self.int_value(args[3]).unwrap()) {
    """+''.join(f'                            {a} => {b},\n' for a,b in link.items())+"""
                                (1,2)|(1,3)|(8,0)|(10,2)=>continue,
                                _=>panic!("unexpected export"),
                            };
                            assert!(name.ends_with(".f32"));
                            let mut updated=args.clone();
                            updated[1]=self.i32(id);
                            updated[3]=self.i8(col);
                            if let Op::Call(_,args)=&mut self.insts[i as usize].op { *args=updated; }
                        }
                    }
                    keep.push(i);
                }
                self.blocks[b].body=keep;
            }
            assert_eq!(count,33);
        }
    }
    """
    rs=Path('crates/larp-shader/src/emit/bitcode.rs')
    (sandbox/rs).write_text((repo/rs).read_text('utf8')+remap,encoding='utf8')
    rs=rs.with_name('lower.rs')
    s=(repo/rs).read_text('utf8')
    s=change(s,'            self.s.finish()','if crate::emit::LINK.get() {'+finish+'    self.s.m.pack_linked_outputs(); }\n    self.s.finish()')
    (sandbox/rs).write_text(s,encoding='utf8')

    # Register only in the disposable translator. No production module or cache key changes.
    module = sandbox / rs.with_name('mod.rs')
    with module.open('a', encoding='utf8') as f:
        f.write('\nthread_local!{ pub static LINK: std::cell::Cell<bool> = const {std::cell::Cell::new(false)}; }\n')
    example = sandbox / 'crates/larp-shader/examples/pack_v1.rs'
    example.parent.mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name('pack.rs'),example)


def build(shader_list, destination, temp):
    sandbox = temp / 'workspace'
    sandbox.mkdir()
    for name in ['Cargo.toml','Cargo.lock','rust-toolchain.toml']:
        shutil.copyfile(repo/name, sandbox/name)
    for name in ['crates','apps','shaders']:
        shutil.copytree(repo/name, sandbox/name, ignore=shutil.ignore_patterns('target','.git'))
    instrument(sandbox)
    env = dict(os.environ, CARGO_TARGET_DIR=str(temp/'target'))
    subprocess.run(['cargo','build','--offline','--locked','-p','larp-shader','--example','pack_v1'],
                   cwd=sandbox,env=env,check=True)
    output = temp / 'payload'
    output.mkdir()
    for wave in ['64','32']:
        subprocess.run([temp/'target/debug/examples/pack_v1.exe',shader_list,output],
                       cwd=sandbox,env=dict(env,WAVE=wave),check=True)
    for key, expected in [
        ('64ea0f3428db6a24','466e66091f02202863e3f98d45624b27bd6e358109cb4d71fcb064c3ea427d77'),
        ('6539386abadf88c7','8e6d3ca55779b881a1d1920246e8cf1faf76abc0d2ca47ee809aabc6cffa8ebd')
    ]:
        path = temp / (key+'.pixel.hlsl')
        template = (src/path.name).read_text('utf8')
        wrapped = compact((src/'voxel_foliage_ps.hlsli').read_text('utf8'))
        path.write_text(template.replace('#include "voxel_foliage_ps.hlsli"',wrapped),encoding='utf8')
        code, _ = compile_one(path,1000000)
        if hashlib.sha256(code).hexdigest()!=expected:
            raise RuntimeError(f'Unexpected PS bytecode for {key}. Check SDK and shader source versions.')
        (output/(key+'.dxil')).write_bytes(code)
    shutil.copytree(output,destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shaders',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    dest=args.destination.resolve()
    if dest.exists() or dest.is_relative_to(repo):
        parser.error('Use a new directory outside the repository')
    if not args.shaders.is_file() or not dxc.is_file():
        parser.error('Missing shader list or SDK compiler. DXC can point to dxc.exe.')
    with tempfile.TemporaryDirectory() as folder:
        build(args.shaders.resolve(),dest,Path(folder))
    print('Verified and written:',dest)
