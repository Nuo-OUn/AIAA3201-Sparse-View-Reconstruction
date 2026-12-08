"""Offline safety/format tests: generated tiny ZIP bytes only; no benchmark payload."""
import argparse
import copy
import io
import json
from pathlib import Path
import struct
import tempfile
import urllib.request
import zipfile
from unittest import mock
import sintel_fetch as fetch


def main():
    tests=[]
    def check(name,fn):
        try:fn();tests.append({'name':name,'status':'PASS'})
        except Exception as e:tests.append({'name':name,'status':'FAIL','error':repr(e)})
    def rejects(fn,kind=Exception):
        try:fn()
        except kind:return
        raise AssertionError('expected rejection')
    def eq(a,b):
        if a!=b:raise AssertionError((a,b))
    # Creating ZIPs in memory is independent of the production extraction function.
    name='training/clean/alley_1/frame_0001.png';payload=b'offline tiny member fixture\0'*23
    def make(compression):
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w',compression=compression) as z:z.writestr(name,payload)
        data=b.getvalue()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info=z.getinfo(name);end=z.start_dir-1
        row={'name':name,'bytes':len(payload),'compressed_bytes':info.compress_size,'compression':compression,'crc32':info.CRC,'start':0,'end':end,'range_bytes':end+1}
        return data[:end+1],row
    block,row=make(8)
    check('deflate_independent_zip_roundtrip',lambda:eq(fetch.decode_member(block,row),payload))
    stored,stored_row=make(0)
    check('stored_independent_zip_roundtrip',lambda:eq(fetch.decode_member(stored,stored_row),payload))
    check('truncated_range_rejected',lambda:rejects(lambda:fetch.decode_member(block[:-1],row),ValueError))
    check('excess_range_rejected',lambda:rejects(lambda:fetch.decode_member(block+b'x',row),ValueError))
    bad_crc=dict(row,crc32=row['crc32']^1)
    check('central_crc_mismatch_rejected',lambda:rejects(lambda:fetch.decode_member(block,bad_crc),ValueError))
    wrong_name=dict(row,name=name.replace('0001','0002'))
    check('member_identity_mismatch_rejected',lambda:rejects(lambda:fetch.decode_member(block,wrong_name),ValueError))
    encrypted=bytearray(block);struct.pack_into('<H',encrypted,6,1)
    check('encrypted_member_rejected',lambda:rejects(lambda:fetch.decode_member(bytes(encrypted),row),ValueError))
    malformed=bytearray(block);struct.pack_into('<H',malformed,28,65535)
    check('out_of_range_local_extra_rejected',lambda:rejects(lambda:fetch.decode_member(bytes(malformed),row),ValueError))
    local_crc=bytearray(block);struct.pack_into('<I',local_crc,14,row['crc32']^1)
    check('local_crc_mismatch_rejected',lambda:rejects(lambda:fetch.decode_member(bytes(local_crc),row),ValueError))
    archive={'url':'https://example.invalid/synthetic.zip','size':len(block)+20,'etag':'"synthetic-etag"'}
    class Response:
        def __init__(self,status=206,etag=archive['etag'],range_value=None):
            self.status=status;self.headers={'ETag':etag,'Content-Range':range_value or f"bytes 0-{len(block)-1}/{archive['size']}"};self.read_calls=0
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read(self,n):self.read_calls+=1;eq(n,len(block)+1);return block
    good=Response()
    def opener(request,timeout):
        eq(request.get_header('Range'),f'bytes=0-{len(block)-1}')
        eq(request.get_header('If-match'),archive['etag'])
        return good
    check('range_headers_and_bounded_read',lambda:eq(fetch.read_verified_range(archive,row,opener),block))
    for label,response in [('ignored_range',Response(status=200)),('changed_etag',Response(etag='"changed"')),('wrong_range',Response(range_value='bytes 1-10/20'))]:
        def fail_before_body(r=response):
            rejects(lambda:fetch.read_verified_range(archive,row,lambda *a,**kw:r),ValueError);eq(r.read_calls,0)
        check(label+'_rejected_before_body',fail_before_body)
    for invalid in ['/training/clean/alley_1/frame_0001.png','training/../escape','C:/escape','training\\clean\\alley_1\\frame_0001.png','training/clean/alley_1/file.txt']:
        check('reject_path_'+invalid,lambda x=invalid:rejects(lambda:fetch.safe_name(x),ValueError))
    with tempfile.TemporaryDirectory(prefix='sintel-fetch-tests-') as tmp:
        root=Path(tmp)/'dataset';root.mkdir()
        target=fetch.destination(root,name)
        check('atomic_exclusive_publish',lambda:fetch.publish(root,row,payload))
        check('published_bytes_exact',lambda:eq(target.read_bytes(),payload))
        check('complete_native_layout',lambda:fetch.verify_layout(root,{'files':[row]},complete=True))
        extra=target.parent/'frame_0002.png';extra.write_bytes(b'fixture')
        check('unexpected_native_glob_input_rejected',lambda:rejects(lambda:fetch.verify_layout(root,{'files':[row]}),ValueError))
        extra.unlink()
        before=target.stat().st_mtime_ns
        check('identical_existing_reuse',lambda:fetch.publish(root,row,payload))
        check('identical_reuse_does_not_write',lambda:eq(target.stat().st_mtime_ns,before))
        check('known_sha_mismatch_rejected',lambda:rejects(lambda:fetch.verify_existing(target,row,'0'*64),ValueError))
        target.write_bytes(b'pre-existing different data');old=target.read_bytes()
        check('different_existing_rejected',lambda:rejects(lambda:fetch.publish(root,row,payload),ValueError))
        check('different_existing_preserved',lambda:eq(target.read_bytes(),old))
        approval=Path(tmp)/'approval.json'
        p={'scope':'alley_1','plan_sha256':'b'*64}
        args=argparse.Namespace(approved_sintel_download=False,approval_receipt=None)
        check('missing_approval_rejected',lambda:rejects(lambda:fetch.check_approval(args,p),PermissionError))
        args.approval_receipt=approval
        approval.write_text(json.dumps({'approved':True,'scope':'full_official_sintel','plan_sha256':'b'*64,'approved_by':'user','authorization_evidence':'test fixture, not actual authorization'}))
        check('wrong_scope_approval_rejected',lambda:rejects(lambda:fetch.check_approval(args,p),PermissionError))
        approval.write_text(json.dumps({'approved':True,'scope':'alley_1','plan_sha256':'c'*64,'approved_by':'user','authorization_evidence':'test fixture, not actual authorization'}))
        check('stale_plan_approval_rejected',lambda:rejects(lambda:fetch.check_approval(args,p),PermissionError))
        approval.write_text(json.dumps({'approved':True,'scope':'alley_1','plan_sha256':'b'*64,'approved_by':'user','authorization_evidence':'test fixture, not actual authorization'}))
        check('matching_approval_accepted_without_download',lambda:eq(fetch.check_approval(args,p)['scope'],'alley_1'))
        args.approved_sintel_download=True;args.approval_receipt=None
        check('explicit_approval_flag_gate',lambda:eq(fetch.check_approval(args,p)['mechanism'],'explicit_cli_flag'))
        outside=Path(tmp)/'outside';outside.mkdir()
        symlink_root=Path(tmp)/'symlinkroot';symlink_root.mkdir()
        try:
            (symlink_root/'training').symlink_to(outside,target_is_directory=True)
            check('symlink_escape_rejected',lambda:rejects(lambda:fetch.destination(symlink_root,name),ValueError))
        except OSError as e:tests.append({'name':'symlink_escape_rejected','status':'SKIP','reason':repr(e)})
    with mock.patch.object(urllib.request,'urlopen',side_effect=AssertionError('network forbidden')):
        for scope in fetch.EXPECTED:
            def plan_test(s=scope):
                p=fetch.build_plan(s);eq(p['member_count'],fetch.EXPECTED[s][0]);eq(p['network_bytes_during_plan'],0)
                eq(sum(x['selected_depth'] for x in p['layout']),10 if s=='alley_1' else 160)
            check('offline_plan_layout_'+scope,plan_test)
    summary={'status':'PASS' if all(x['status'] in ('PASS','SKIP') for x in tests) else 'FAIL','tests':tests,
             'test_count':len(tests),'test_script_sha256':fetch.digest(Path(__file__).read_bytes()),
             'fetch_script_sha256':fetch.digest(Path(fetch.__file__).read_bytes()),'network_bytes':0,'gpu_seconds':0,
             'scope':'Independent synthetic ZIP parser, immutable publication, path/approval failures, native metadata-only layout. No live HTTP payload test.'}
    out=fetch.RECEIPTS/'offline_tests.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary))
    if summary['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
