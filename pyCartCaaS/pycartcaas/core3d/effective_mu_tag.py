"""Authorize the optional private byte labels for a complete, normally materialized viscosity field."""
from weakref import ref


def publish(fields,q,mu,word):
    if not word:
        return
    try:
        stamps=(q._version,fields._version,mu._version)
    except RuntimeError:
        return
    fields._pcc_effective_mu_tag=(ref(q),ref(mu),stamps,word)


def for_direction(fields,q,mu):
    tag=getattr(fields,'_pcc_effective_mu_tag',None)
    if tag is None or tag[0]() is not q or tag[1]() is not mu:
        return 0.
    try:
        stamps=(q._version,fields._version,mu._version)
    except RuntimeError:
        return 0.
    return tag[3] if stamps==tag[2] else 0.
