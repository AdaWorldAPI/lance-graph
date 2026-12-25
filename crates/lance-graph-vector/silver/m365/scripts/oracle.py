"""Independent scalar oracle for m365.silver.v1: reads the same envelopes, writes expected silver.jsonl and rejects.jsonl.
Usage: python3 -I feed.py <dir> | python3 -I oracle.py <out dir>"""
import calendar, hashlib, json, re, sys
class Refuse(Exception): pass
def sha(s): return hashlib.sha256(s.encode("utf-8")).hexdigest()
S = {
 "entra_signin": ("entra", "signin", {"native_id": ["id"], "event_time_raw": ["createdDateTime"], "correlation_id": ["correlationId"],
    "actor_id": ["userId"], "actor_upn": ["userPrincipalName"], "actor_display_name": ["userDisplayName"],
    "actor_app_id": ["servicePrincipalId"], "actor_app_name": ["servicePrincipalName"], "app_id": ["appId"],
    "app_display_name": ["appDisplayName"], "resource_id": ["resourceId"], "client_ip": ["ipAddress"], "client_app": ["clientAppUsed"],
    "ca_status": ["conditionalAccessStatus"], "risk_level": ["riskLevelAggregated"], "risk_state": ["riskState"],
    "failure_reason": ["status", "failureReason"], "geo_country": ["location", "countryOrRegion"], "geo_city": ["location", "city"],
    "device_id": ["deviceDetail", "deviceId"], "device_os": ["deviceDetail", "operatingSystem"]},
    {"error_code": ["status", "errorCode"]}, {"is_interactive": ["isInteractive"]}, ["native_id", "event_time_raw", "error_code"]),
 "entra_audit": ("entra", "directory_audit", {"native_id": ["id"], "event_time_raw": ["activityDateTime"], "correlation_id": ["correlationId"],
    "operation": ["activityDisplayName"], "category": ["category"], "operation_type": ["operationType"], "outcome_raw": ["result"],
    "outcome_reason": ["resultReason"], "logged_by": ["loggedByService"], "actor_user_id": ["initiatedBy", "user", "id"],
    "actor_upn": ["initiatedBy", "user", "userPrincipalName"], "client_ip": ["initiatedBy", "user", "ipAddress"],
    "actor_app_id": ["initiatedBy", "app", "servicePrincipalId"], "actor_app_name": ["initiatedBy", "app", "displayName"],
    "target_id": ["targetResources", 0, "id"], "target_type": ["targetResources", 0, "type"], "target_name": ["targetResources", 0, "displayName"]},
    {}, {}, ["native_id", "event_time_raw", "operation"]),
 "o365_audit": ("o365", "audit", {"native_id": ["Id"], "event_time_raw": ["CreationTime"], "operation": ["Operation"],
    "source_tenant_id": ["OrganizationId"], "workload": ["Workload"], "outcome_raw": ["ResultStatus"], "actor_upn": ["UserId"],
    "actor_key": ["UserKey"], "client_ip": ["ClientIP"], "target_id": ["ObjectId"]},
    {"record_type": ["RecordType"], "user_type": ["UserType"]}, {}, ["native_id", "event_time_raw", "operation", "source_tenant_id", "record_type"]),
 "defender_alert": ("defender", "alert", {"native_id": ["id"], "event_time_raw": ["createdDateTime"], "provider_alert_id": ["providerAlertId"],
    "incident_id": ["incidentId"], "source_tenant_id": ["tenantId"], "title": ["title"], "category": ["category"], "severity": ["severity"],
    "status": ["status"], "classification": ["classification"], "determination": ["determination"], "service_source": ["serviceSource"],
    "detection_source": ["detectionSource"], "last_update_raw": ["lastUpdateDateTime"]}, {}, {}, ["native_id", "event_time_raw"]),
}
WRAP = {"entra_signin": ["SignInLogs", "NonInteractiveUserSignInLogs", "ServicePrincipalSignInLogs", "ManagedIdentitySignInLogs"], "entra_audit": ["AuditLogs"]}
def dig(o, path):
    for seg in path:
        if isinstance(seg, int):
            if not isinstance(o, list) or seg >= len(o): return None
            o = o[seg]
        else:
            if not isinstance(o, dict) or seg not in o: return None
            o = o[seg]
    return o
def typed(ev, spec, ok, code):
    out, bad = {}, []
    for k in sorted(spec):
        v = dig(ev, spec[k])
        if v == "": v = None
        if v is not None and not ok(v): bad.append(k)
        out[k] = v
    if bad: raise Refuse(code + ": " + ",".join(bad))
    return out
def one(e):
    path, line = e["file"], e["message"]
    d = {"mapping_version": "m365.silver.v1", "src_file": path, "src_line": e["line_no"], "raw": line}
    if not path.startswith("tenants/"): raise Refuse("E_TENANT_MISSING: path is not under tenants/<tenant>/")
    m = re.match(r"^tenants/([^/]+)/m365/([^/]+)/[^/]+$", path)
    if not m: raise Refuse("E_PROFILE_UNRECOGNIZED: " + path)
    tenant, profile = m.group(1), m.group(2)
    if not re.match(r"^[a-z][a-z0-9_]{0,31}$", tenant): raise Refuse("E_TENANT_INVALID: " + tenant)
    if profile not in S: raise Refuse("E_PROFILE_UNRECOGNIZED: " + path)
    d["tenant"], d["source_profile"] = tenant, profile
    k = re.search(r"_k([0-9]{1,18})\.[a-z]+$", path)
    d["knowledge_time_us"] = int(k.group(1)) if k else None
    expect = e.get("expect_org")
    if expect is not None and not isinstance(expect, str): raise Refuse("E_ENVELOPE: expect_org is not a string")
    try: ev = json.loads(line)
    except ValueError: raise Refuse("E_JSON_SYNTAX: the line is not JSON")
    if not isinstance(ev, dict): raise Refuse("E_JSON_SHAPE: the record is not an object")
    wrap_org = wrap_cat = None
    if profile in WRAP and isinstance(ev.get("properties"), dict) and isinstance(ev.get("category"), str):
        if ev["category"] not in WRAP[profile]: raise Refuse("E_CATEGORY_MISMATCH: " + ev["category"])
        wrap_cat = ev["category"]
        wrap_org = None if ev.get("tenantId") == "" else ev.get("tenantId")
        if wrap_org is not None and not isinstance(wrap_org, str): raise Refuse("E_TYPE_STRING: tenantId")
        ev = ev["properties"]
    source, kind, ss, isp, bs, req = S[profile]
    d["source"], d["obs_kind"] = source, kind
    vals = typed(ev, ss, lambda v: isinstance(v, str), "E_TYPE_STRING")
    vals.update(typed(ev, isp, lambda v: isinstance(v, int) and not isinstance(v, bool), "E_TYPE_INTEGER"))
    vals.update(typed(ev, bs, lambda v: isinstance(v, bool), "E_TYPE_BOOLEAN"))
    for r in req:
        if vals[r] is None: raise Refuse("E_REQUIRED_MISSING: " + r)
    d.update(vals)
    if isinstance(d.get("actor_upn"), str): d["actor_upn"] = d["actor_upn"].lower()
    low = lambda v: v.lower() if isinstance(v, str) else None
    if profile == "entra_signin":
        d.update(source_tenant_id=wrap_org, operation="signin", outcome="success" if d["error_code"] == 0 else "failure")
        if wrap_cat in ("ServicePrincipalSignInLogs", "ManagedIdentitySignInLogs"): kind = "app"
        elif wrap_cat or d["actor_id"] is not None or d["actor_upn"] is not None: kind = "user"
        else: kind = "app" if d["actor_app_id"] is not None else None
        d["actor_kind"] = kind
        if kind == "app": d["actor_id"] = d["actor_app_id"]
    elif profile == "entra_audit":
        d["source_tenant_id"] = wrap_org
        u, a = d["actor_user_id"], d["actor_app_id"]
        d["actor_kind"] = "user" if u is not None else ("app" if a is not None else None)
        d["actor_id"] = u if u is not None else a
        tr = ev.get("targetResources")
        d["target_count"] = len(tr) if isinstance(tr, list) else None
        d["outcome"] = low(d["outcome_raw"])
    elif profile == "o365_audit":
        d["outcome"] = low(d["outcome_raw"])
    else:
        mt = None if ev.get("mitreTechniques") == "" else ev.get("mitreTechniques")
        if mt is not None and not isinstance(mt, list): raise Refuse("E_TYPE_ARRAY: mitreTechniques")
        if isinstance(mt, list):
            if any(not isinstance(x, str) for x in mt): raise Refuse("E_TYPE_STRING: mitreTechniques")
            d["mitre_count"], d["mitre_techniques"] = len(mt), (",".join(mt) if mt else None)
        else: d["mitre_count"], d["mitre_techniques"] = None, None
    org = d["source_tenant_id"]
    if isinstance(org, str):
        d["source_tenant_id"] = org.lower()
        if expect is not None and expect.lower() != org.lower():
            raise Refuse("E_TENANT_MISMATCH: the record names another organization than this source is bound to")
    raw = d["event_time_raw"]
    t = re.match(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,7}))?(Z?)$", raw)
    if not t: raise Refuse("E_TIMESTAMP_SYNTAX: " + raw)
    if profile != "o365_audit" and t.group(8) != "Z": raise Refuse("E_TIMESTAMP_ZONE: " + raw)
    y, mo, dd, h, mi, s = (int(t.group(i)) for i in range(1, 7))
    if not (1 <= mo <= 12 and 1 <= dd <= calendar.monthrange(y, mo)[1] and h < 24 and mi < 60 and s < 60): raise Refuse("E_TIMESTAMP_SYNTAX: " + raw)
    f7 = (t.group(7) or "").ljust(7, "0")
    d["event_time_s"] = calendar.timegm((y, mo, dd, h, mi, s)); d["event_time_frac_us"] = int(f7[:6])
    d["event_time_us"] = d["event_time_s"] * 1000000 + d["event_time_frac_us"]
    d["event_time_100ns"] = int(f7[6])
    d["_timestamp"] = d["event_time_us"]
    d["obs_key"] = "|".join([tenant, profile, d["native_id"]])
    d["obs_id"] = sha(d["obs_key"]); d["content_hash"] = sha(line)
    d["lg"] = {"event_id": sha(d["obs_id"] + "|" + d["content_hash"]), "schema_rev": "m365.silver.v1", "source": profile, "origin": "vector"}
    return d
out = sys.argv[1]
with open(out + "/silver.jsonl", "w") as s, open(out + "/rejects.jsonl", "w") as r:
    for l in sys.stdin:
        e = json.loads(l)
        try: s.write(json.dumps(one(e), sort_keys=True, ensure_ascii=False) + "\n")
        except Refuse as x:
            m = str(x)
            r.write(json.dumps({"src_file": e["file"], "src_line": e["line_no"], "raw": e["message"], "reason": m, "code": m.split(":")[0]}, sort_keys=True, ensure_ascii=False) + "\n")
