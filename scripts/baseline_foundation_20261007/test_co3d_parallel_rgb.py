"""Offline concurrency, reservation, compatibility and ordered-coverage tests."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

import co3d_parallel_rgb as subject
source=subject.source


class Response(io.BytesIO):
    def __init__(self,payload=b'abcd',status=206,start=0,end=3,size=10,**headers):
        super().__init__(payload);self.status=status;self.read_sizes=[]
        self.headers={'Content-Range':f'bytes {start}-{end}/{size}','Content-Length':str(end-start+1),
                      'ETag':'pinned',**headers}
    def read(self,n=-1):
        self.read_sizes.append(n);return super().read(n)


class Offline(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='co3d_parallel_offline_')
        self.root=Path(self.tmp.name)
        self.patches=[mock.patch.object(source,'BASE',self.root/'receipts'),
            mock.patch.object(source,'CACHE',self.root/'cache'),mock.patch.object(source,'RAW',self.root/'raw'),
            mock.patch.object(source,'open_bounded',side_effect=AssertionError('External network forbidden in offline tests'))]
        for patch in self.patches:patch.start()
        source.BASE.mkdir();self.ledger=source.BASE/'network_reservations.jsonl';self.ledger.write_text('')
    def tearDown(self):
        for patch in reversed(self.patches):patch.stop()
        self.tmp.cleanup()
    def transfer(self,cap=100,opener=None,deadline=1000,clock=lambda:0,lock_alive=lambda:True):
        return subject.ParallelTransfer(cap,deadline_monotonic=deadline,lock_alive=lock_alive,
                                        opener=opener or mock.Mock(return_value=Response()),clock=clock)
    def get(self,transfer,name='part'):
        return transfer.get('https://example.invalid/archive.zip',0,3,10,'pinned',name)
    def reserve_old(self,count):
        with self.ledger.open('a') as stream:
            stream.write(json.dumps({'reserved_bytes':count,'start':0,'end':count-1})+'\n')

    def test_concurrent_cap_includes_failed_prior_requests(self):
        self.reserve_old(2)
        calls=[];gate=threading.Barrier(8)
        def opener(*args,**kwargs):calls.append(1);return Response()
        # Distinct Transfer instances share the same atomic ledger lock.
        transfers=[self.transfer(10,opener=opener) for _ in range(8)]
        def attempt(i):
            gate.wait()
            try:return self.get(transfers[i],f'part{i}')
            except RuntimeError:return None
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(attempt,range(8)))
        self.assertEqual(self.transfer(10).spent,10)
        self.assertEqual(len(calls),2)
        self.assertEqual(len(self.ledger.read_text().splitlines()),3)

    def test_each_reservation_rereads_ledger(self):
        opener=mock.Mock(return_value=Response());transfer=self.transfer(10,opener=opener)
        self.get(transfer,'first');self.reserve_old(4)
        with self.assertRaisesRegex(RuntimeError,'DOWNLOAD_CAP_STOP'):self.get(transfer,'second')
        self.assertEqual(opener.call_count,1);self.assertEqual(transfer.read_spent(),8)

    def test_same_cache_concurrent_calls_only_download_once(self):
        calls=[]
        def opener(*args,**kwargs):calls.append(1);time.sleep(.01);return Response()
        transfer=self.transfer(4,opener=opener)
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(lambda _:self.get(transfer),range(8))),[b'abcd']*8)
        self.assertEqual(len(calls),1);self.assertEqual(transfer.read_spent(),4)

    def test_cache_compatible_with_original_transfer_both_directions(self):
        identity=dict(url='https://example.invalid/archive.zip',start=0,end=3,size=10,etag='pinned')
        source.CACHE.mkdir();(source.CACHE/'part').write_bytes(b'abcd')
        source.save(source.CACHE/'part.json',{'request':identity,'bytes':4,'sha256':source.sha(b'abcd')})
        self.reserve_old(4);opener=mock.Mock()
        self.assertEqual(self.get(self.transfer(8,opener=opener)),b'abcd');opener.assert_not_called()
        response=Response();self.get(self.transfer(8,opener=lambda *_a,**_k:response),'new')
        self.assertEqual(source.Transfer(8).get(identity['url'],0,3,10,'pinned','new'),b'abcd')
        self.assertEqual(response.read_sizes,[4]);self.assertEqual(self.transfer(8).spent,8)

    def test_orphans_fail_before_reservation_or_request(self):
        source.CACHE.mkdir()
        for name in ['part','part.json']:
            path=source.CACHE/name;path.write_text('orphan');opener=mock.Mock()
            with self.assertRaises(FileExistsError):self.get(self.transfer(opener=opener))
            opener.assert_not_called();self.assertEqual(self.ledger.read_text(),'');path.unlink()

    def test_corrupt_cache_rejected_without_network(self):
        self.get(self.transfer());(source.CACHE/'part').write_bytes(b'wrong');opener=mock.Mock()
        with self.assertRaisesRegex(ValueError,'identity/hash'):self.get(self.transfer(opener=opener))
        opener.assert_not_called();self.assertEqual(self.transfer().spent,4)

    def test_response_headers_fail_before_any_body_read(self):
        variants=[{'status':200},{'Content-Range':'bytes 1-4/10'},{'ETag':'changed'},
                  {'Content-Length':'5'},{'Content-Encoding':'gzip'}]
        for i,changed in enumerate(variants):
            response=Response(**changed)
            with self.assertRaises(ValueError):self.get(self.transfer(opener=lambda *_a,**_k:response),f'part{i}')
            self.assertEqual(response.read_sizes,[])
        self.assertEqual(self.transfer().spent,20)

    def test_truncation_is_charged_and_not_retried(self):
        response=Response(b'abc');opener=mock.Mock(return_value=response);transfer=self.transfer(opener=opener)
        with self.assertRaisesRegex(ValueError,'Truncated'):self.get(transfer)
        with self.assertRaisesRegex(RuntimeError,'PARALLEL_STOP'):self.get(transfer)
        self.assertEqual(opener.call_count,1);self.assertEqual(transfer.read_spent(),4)
        self.assertFalse((source.CACHE/'part').exists())

    def test_body_never_read_above_reservation(self):
        response=Response(b'abcde');self.assertEqual(self.get(self.transfer(4,opener=lambda *_a,**_k:response)),b'abcd')
        self.assertEqual(response.read_sizes,[4]);self.assertEqual(self.transfer(4).spent,4)

    def test_deadline_and_lock_failure_start_no_get_or_head(self):
        for options in [dict(deadline=99),dict(lock_alive=lambda:False)]:
            opener=mock.Mock();transfer=self.transfer(opener=opener,**options)
            with self.assertRaises((TimeoutError,RuntimeError)):self.get(transfer)
            opener.assert_not_called();self.assertEqual(self.ledger.read_text(),'')
            transfer=self.transfer(opener=opener,**options)
            with self.assertRaises((TimeoutError,RuntimeError)):
                subject.archive_index_with_guard(transfer)(transfer,'https://example.invalid/archive.zip')
            opener.assert_not_called()

    def test_redirect_handler_reads_no_body(self):
        response=Response(b'large redirect body');request=urllib.request.Request('https://example.invalid/a.zip')
        with self.assertRaises(urllib.error.HTTPError):
            source.NoRedirect().http_error_302(request,response,302,'Found',{'location':'https://example.invalid/b.zip'})
        self.assertEqual(response.read_sizes,[])

    def test_missing_or_corrupt_ledger_fails_closed(self):
        self.ledger.unlink()
        with self.assertRaisesRegex(ValueError,'ledger'):self.transfer()
        self.ledger.write_text('{"reserved_bytes":4')
        with self.assertRaises(json.JSONDecodeError):self.transfer()

    def test_original_archive_index_and_member_pipeline_resume_without_requests(self):
        from PIL import Image
        image=io.BytesIO();Image.new('RGB',(3,2),(23,47,89)).save(image,format='JPEG');pixels=image.getvalue()
        names=[f'alpha/seq/images/{i}.jpg' for i in range(3)]
        archive=io.BytesIO()
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as output:
            for name in names:output.writestr(name,pixels)
        blob=archive.getvalue();calls=[];responses=[]
        url='https://example.invalid/alpha_001.zip'
        def opener(request,timeout):
            calls.append(request.get_method())
            if request.get_method()=='HEAD':
                response=Response(b'',status=200,**{'Content-Length':str(len(blob))})
            else:
                bounds=request.get_header('Range').removeprefix('bytes=').split('-')
                start,end=map(int,bounds)
                response=Response(blob[start:end+1],start=start,end=end,size=len(blob))
            responses.append(response);return response
        selection={'selected':[{'category':'alpha','filenames':[names[2],names[0]]}]}
        links={'alpha':['unused_annotation_archive',url]}
        transfer=self.transfer(cap=100000,opener=opener)
        files=subject.download_category('alpha',selection,links,transfer)
        self.assertEqual([r['name'] for r in files],[names[0],names[2]])  # Original central-directory order.
        self.assertFalse((source.RAW/names[1]).exists())
        subject.validate_coverage(files,selection)
        for response in responses:
            self.assertEqual(response.read_sizes,[] if response.status==200 else [int(response.headers['Content-Length'])])
        before={name:(source.RAW/name).stat().st_mtime_ns for name in [names[0],names[2]]}
        spent=transfer.read_spent();no_network=mock.Mock(side_effect=AssertionError('Resume must use verified cache'))
        resumed=subject.download_category('alpha',selection,links,self.transfer(cap=100000,opener=no_network))
        self.assertEqual(resumed,files);no_network.assert_not_called()
        self.assertEqual(before,{name:(source.RAW/name).stat().st_mtime_ns for name in before})
        self.assertEqual(self.transfer(cap=100000).spent,spent)

    def _coverage_context(self):
        selected=[];rows={}
        for category in ['alpha','beta']:
            names=[f'{category}/seq/images/{i}.jpg' for i in range(10)]
            selected.append({'category':category,'sequence':'seq','frame_indices':list(range(10)),'filenames':names})
            rows[category]=[]
            for name in names:
                data=name.encode();path=source.RAW/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
                rows[category].append({'name':name,'sha256':source.sha(data),'bytes':len(data),'source_url':'offline','etag':'pinned','crc32':0})
        selection={'categories':['alpha','beta'],'selected':selected,'native_skipped':[],
                   'sequence_count':2,'frame_count':20,'pair_count':90}
        source.save(source.BASE/'selection.json',selection)
        plan={'categories':['alpha','beta']};source.save(source.BASE/'download_plan.json',plan)
        return (plan,selection,subject.file_sha(source.BASE/'download_plan.json')),rows

    def test_complete_order_is_category_order_not_thread_finish_order(self):
        context,rows=self._coverage_context();finished=[];beta_done=threading.Event()
        def worker(category,*_args):
            if category=='alpha':self.assertTrue(beta_done.wait(2))
            finished.append(category)
            if category=='beta':beta_done.set()
            return rows[category]
        original_read=source.read
        def read(path):
            if Path(path).name=='co3d_links.json':return {'full':{}}
            return original_read(path)
        with mock.patch.object(subject,'validate_context',return_value=context),mock.patch.object(subject,'download_category',side_effect=worker),mock.patch.object(source,'read',side_effect=read):
            result=subject.fetch_rgb_parallel('offline',deadline_monotonic=time.monotonic()+1000,lock_alive=lambda:True,max_workers=2)
        self.assertEqual(finished,['beta','alpha'])
        self.assertEqual([r['name'] for r in result['files']],[r['name'] for c in ['alpha','beta'] for r in rows[c]])
        self.assertEqual(result['plan_sha256'],context[2]);self.assertIn('executor_sha256',result)
        self.assertFalse(result['selection_recomputed']);self.assertEqual(result['frame_count'],20)

    def test_missing_extra_duplicate_coverage_never_completes(self):
        context,rows=self._coverage_context();allrows=rows['alpha']+rows['beta']
        for wrong in [allrows[:-1],allrows+[allrows[0]],allrows+[dict(allrows[0],name='extra')]]:
            with self.assertRaisesRegex(ValueError,'coverage'):subject.validate_coverage(wrong,context[1])
        self.assertFalse((source.BASE/'complete.json').exists())

    def test_worker_exception_never_emits_complete_or_retries(self):
        context,rows=self._coverage_context();calls=[]
        def worker(category,*_args):calls.append(category);raise TimeoutError('offline timeout')
        original_read=source.read
        def read(path):
            return {'full':{}} if Path(path).name=='co3d_links.json' else original_read(path)
        with mock.patch.object(subject,'validate_context',return_value=context),mock.patch.object(subject,'download_category',side_effect=worker),mock.patch.object(source,'read',side_effect=read):
            with self.assertRaisesRegex(RuntimeError,'PARTIAL_OR_FAILED'):
                subject.fetch_rgb_parallel('offline',deadline_monotonic=time.monotonic()+1000,lock_alive=lambda:True,max_workers=2)
        self.assertEqual(len(calls),len(set(calls)));self.assertFalse((source.BASE/'complete.json').exists())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--receipt',type=Path,required=True);args=parser.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Offline)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    source.save(args.receipt,{'status':'PASS' if result.wasSuccessful() else 'FAIL','tests':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'external_requests':0,'gpu_seconds':0,
        'executor_sha256':subject.file_sha(subject.__file__),'test_sha256':subject.file_sha(__file__),
        'frozen_downloader_sha256':subject.file_sha(source.__file__)})
    raise SystemExit(not result.wasSuccessful())
