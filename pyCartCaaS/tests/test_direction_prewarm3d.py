"""A queued divide specialization can only replace its original native cold lookup."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
from pycartcaas.core3d import cute_launch, direction_prewarm as warm


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(warm, "_pending", {})
    monkeypatch.setattr(warm, "_events", [])
    flags=[False]*40
    flags[33:36]=[False,False,1]
    fast=flags.copy()
    fast[33:36]=[True,False,4]
    key=("cuda:0",tuple(flags),(16,)*19,2)
    target=("cuda:0",tuple(fast),key[2],2)
    path=tmp_path/"plan.json"
    path.write_text(json.dumps({"schema":"pycartcaas-direction-divide-twins-v1","targets":[target[1:]]}))
    args=SimpleNamespace(tensors=[SimpleNamespace(dtype="float64",is_contiguous=lambda:True)]*19)
    compiled=object.__new__(cute_launch._FlatLaunch)
    compiled.frame=object()
    compiler=Mock(return_value=compiled)
    monkeypatch.setattr(cute_launch,"compile_launcher",compiler)
    return str(path),key,target,args,compiled,compiler


def test_promotes_only_matching_static_key_and_abi(tmp_path, monkeypatch):
    path,key,target,args,compiled,compiler=_setup(tmp_path,monkeypatch)
    existing = {key:object()}
    warm.prepare(path,key,args,(31,7),0,existing,tuple)
    compiler.assert_called_once()
    assert compiler.call_args.args[0]==target[1]
    assert warm.take(key,args,(31,7),existing) is None
    assert warm.take(target,args,(66,9),existing) is compiled
    assert warm.take(target,args,(66,9),existing) is None
    assert [e[0] for e in warm.statistics()]==["prepared","used"]


def test_cold_fallback_and_concurrent_cache_semantics(tmp_path, monkeypatch):
    path,key,target,args,compiled,compiler=_setup(tmp_path,monkeypatch)
    existing = {key:object()}
    warm.prepare(path,key+((9,),),args,(1,),0,existing,tuple)
    warm.prepare(path,key,args,(1,),0,{**existing,target:compiled},tuple)
    warm.prepare(path+"-missing",key,args,(1,),0,existing,tuple)
    compiler.assert_not_called()
    warm.prepare(path,key,args,(1,),0,existing,tuple)
    warm.prepare(path,key,args,(1,),0,existing,tuple)
    compiler.assert_called_once()
    assert warm.take(target,args,(1.0,),existing) is None
    assert warm.statistics()[-1][0]=="actual_abi_mismatch"
    compiled.frame=None
    warm.prepare(path,key,args,(1,),0,existing,tuple)
    assert warm.take(target,args,(1,),existing) is None
    compiler.side_effect=RuntimeError("experimental compiler unavailable")
    warm.prepare(path,key,args,(1,),0,existing,tuple)
    assert warm.take(target,args,(1,),existing) is None
    assert warm.statistics()[-1][0]=="compile_fallback"


def test_explicit_kernel_cache_reset_discards_unconsumed_twins(tmp_path,monkeypatch):
    path,key,target,args,compiled,compiler=_setup(tmp_path,monkeypatch)
    existing={key:object()}
    warm.prepare(path,key,args,(1,),0,existing,tuple)
    existing.clear()
    assert warm.take(target,args,(1,),existing) is None
    assert warm.statistics()[-1][0]=="native_cache_reset"
