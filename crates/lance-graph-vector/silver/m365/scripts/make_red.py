"""Red controls: each variant removes one safeguard of m365_silver_v1.vrl and must make the comparison fail.
Usage: python3 -I make_red.py <program.vrl> <new out dir>"""
import os, sys
s = open(sys.argv[1]).read(); r = sys.argv[2]; os.makedirs(r)
REDS = {
 "no_org_check": ('if expect_org != null && is_string(org) && downcase(string!(expect_org)) != downcase(string!(org)) {', 'if false {'),
 "empty_is_value": ('sv = map_values(sspec) -> |p| { v = get(ev, array!(p)) ?? null; if v == "" { null } else { v } }', 'sv = map_values(sspec) -> |p| { get(ev, array!(p)) ?? null }'),
 "app_as_user": ('by_app = includes(["ServicePrincipalSignInLogs", "ManagedIdentitySignInLogs"], wrap_cat)', 'by_app = false'),
 "no_zone_check": ('if profile != "o365_audit" && tm.z != "Z" {', 'if false {'),
 "no_type_check": ('bad = filter(iv) -> |_k, v| { v != null && !is_integer(v) }', 'bad = {}'),
 "dedup_on_obs_id": ('sha2(obs_id + "|" + content_hash, variant: "SHA-256")', 'obs_id'),
}
for n, (a, b) in REDS.items():
    assert s.count(a) == 1, n
    open(f"{r}/{n}.vrl", "w").write(s.replace(a, b))
