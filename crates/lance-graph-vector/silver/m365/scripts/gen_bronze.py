"""Writes the synthetic Bronze fixtures. Every value is invented; shapes follow the public Microsoft schemas
(Graph signIn, directoryAudit, security alert v2; Office 365 Management Activity API common schema).
Usage: python3 -I gen_bronze.py <m365-silver dir>"""
import json, os, sys
root = os.path.join(sys.argv[1], "bronze")
ORG_A = "11111111-aaaa-4aaa-8aaa-111111111111"
ORG_B = "22222222-bbbb-4bbb-8bbb-222222222222"
def j(o): return json.dumps(o, separators=(",", ":"), ensure_ascii=False)
def w(rel, lines):
    p = os.path.join(root, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8", newline="").write("".join(l + "\n" for l in lines))
def signin(i, t, upn, code, **kw):
    d = {"id": f"si-{i:04d}", "createdDateTime": t, "userDisplayName": "Synthetic " + str(i), "userPrincipalName": upn,
         "userId": f"0000000{i % 3}-0000-4000-8000-00000000000{i % 3}", "appId": "app-0001", "appDisplayName": "Office 365 Exchange Online",
         "ipAddress": f"203.0.113.{i}", "clientAppUsed": "Browser", "correlationId": f"corr-{i:04d}", "conditionalAccessStatus": "success",
         "isInteractive": True, "riskLevelAggregated": "none", "riskState": "none", "resourceId": "res-0001",
         "status": {"errorCode": code, "failureReason": "Invalid username or password." if code else "Other.", "additionalDetails": None},
         "deviceDetail": {"deviceId": "", "operatingSystem": "Windows 10", "browser": "Edge 131.0.0"},
         "location": {"city": "Mannheim", "state": "Baden-Wurttemberg", "countryOrRegion": "DE", "geoCoordinates": {"latitude": 49.48, "longitude": 8.46}}}
    d.update(kw); return d
A = "tenants/lab_a/m365/"; B = "tenants/lab_b/m365/"
# ---- entra_signin: Graph shape
w(A + "entra_signin/2026-11-30.jsonl", [
    j(signin(1, "2026-11-30T08:15:22Z", "Actor01@lab-a.example", 50126)),
    j(signin(2, "2026-11-30T08:15:23.5Z", "actor01@lab-a.example", 50126)),
    j(signin(3, "2026-11-30T08:15:24.1234567Z", "actor01@lab-a.example", 0)),
    j(signin(4, "2026-11-30T08:16:00Z", "", 0, userId="", isInteractive=False)),            # service principal: empty strings are missing
    j({"id": "si-0005", "createdDateTime": "2026-11-30T08:17:00Z", "status": {"errorCode": 0}}),  # minimal record
    j(signin(1, "2026-11-30T08:15:22Z", "Actor01@lab-a.example", 50126)),                    # exact re-delivery of line 1
    "{not json",
    j([1, 2]),
    j(signin(7, "2026-11-30T08:18:00Z", "a@lab-a.example", 0, id=None)),
    j(signin(8, "2026-11-30T08:18:00Z", "a@lab-a.example", 0, status={"errorCode": "0"})),
    j(signin(9, "2026-11-30T08:18:00Z", "a@lab-a.example", 0, status={"errorCode": 0.0})),
    j(signin(10, "2026-11-30T08:18:00Z", "a@lab-a.example", 0, isInteractive="true")),
    j(signin(11, "2026-11-30T08:18:00Z", "a@lab-a.example", 0, ipAddress=12)),
    j(signin(12, "2026-11-30T08:18:00", "a@lab-a.example", 0)),
    j(signin(13, "2026-11-30 08:18:00Z", "a@lab-a.example", 0)),
    j(signin(14, "2026-02-30T08:18:00Z", "a@lab-a.example", 0)),
    j(signin(15, "2026-11-30T08:18:00.12345678Z", "a@lab-a.example", 0)),
    j({"id": "si-0016", "createdDateTime": "2026-11-30T08:19:00Z"}),
])
# ---- entra_signin: diagnostic-settings wrapper (Event Hub export), with the collector's org binding
def wrap(cat, org, props): return {"time": props.get("createdDateTime") or props.get("activityDateTime"), "resourceId": "/tenants/" + org + "/providers/Microsoft.aadiam", "operationName": "x", "category": cat, "tenantId": org, "properties": props}
w(A + "entra_signin/eventhub_k1796030000000000.jsonl", [
    j(wrap("SignInLogs", ORG_A, signin(20, "2026-11-30T09:00:00.25Z", "actor02@lab-a.example", 0))),
    j(wrap("NonInteractiveUserSignInLogs", ORG_A.upper(), signin(21, "2026-11-30T09:00:01Z", "actor02@lab-a.example", 0, isInteractive=False))),
    j(wrap("SignInLogs", ORG_B, signin(22, "2026-11-30T09:00:02Z", "actor09@lab-b.example", 0))),   # another organization: refused
    j(wrap("AuditLogs", ORG_A, signin(23, "2026-11-30T09:00:03Z", "actor02@lab-a.example", 0))),    # wrong category for this profile
])
# The same native id in another tenant is another observation.
w(B + "entra_signin/2026-11-30.jsonl", [j(signin(1, "2026-11-30T08:15:22Z", "Actor01@lab-a.example", 50126))])
# ---- entra_audit
def audit(i, t, op, by, targets, **kw):
    d = {"id": f"Directory_{i:04d}", "category": "UserManagement", "correlationId": f"acorr-{i:04d}", "result": "success", "resultReason": "",
         "activityDisplayName": op, "activityDateTime": t, "loggedByService": "Core Directory", "operationType": "Update",
         "initiatedBy": by, "targetResources": targets, "additionalDetails": []}
    d.update(kw); return d
U = {"user": {"id": "00000001-0000-4000-8000-000000000001", "displayName": None, "userPrincipalName": "Admin01@lab-a.example", "ipAddress": "203.0.113.50"}, "app": None}
P = {"user": None, "app": {"appId": None, "displayName": "Microsoft Entra Connect", "servicePrincipalId": "sp-0001", "servicePrincipalName": None}}
T = [{"id": "00000002-0000-4000-8000-000000000002", "displayName": "Synthetic 2", "type": "User", "userPrincipalName": "actor02@lab-a.example", "modifiedProperties": [{"displayName": "AccountEnabled", "oldValue": "[true]", "newValue": "[false]"}]}]
w(A + "entra_audit/2026-11-30.jsonl", [
    j(audit(1, "2026-11-30T10:00:00.1234567Z", "Update user", U, T)),
    j(audit(2, "2026-11-30T10:00:05Z", "Add member to group", P, T + [{"id": "grp-0001", "displayName": "Synthetic group", "type": "Group"}], result="failure", resultReason="Insufficient privileges")),
    j(audit(3, "2026-11-30T10:00:06Z", "Reset password", {"user": None, "app": None}, [])),
    j(audit(4, "2026-11-30T10:00:07Z", "Update policy", U, None, result="Success")),
    j(wrap("AuditLogs", ORG_A, audit(5, "2026-11-30T10:00:08Z", "Delete user", U, T))),
    j(audit(6, "2026-11-30T10:00:09Z", "", U, T)),
    j(audit(7, "2026-11-30T10:00:10Z", "Update user", U, [{"id": 7, "type": "User"}])),
    j(wrap("AuditLogs", ORG_B, audit(8, "2026-11-30T10:00:11Z", "Delete user", U, T))),   # another organization: refused
])
# ---- o365_audit (Management Activity API): CreationTime is UTC without a designator
def mgmt(i, t, op, wl, rt, **kw):
    d = {"CreationTime": t, "Id": f"0000{i:04d}-0000-4000-8000-00000000{i:04d}", "Operation": op, "OrganizationId": ORG_A, "RecordType": rt,
         "ResultStatus": "Succeeded", "UserKey": "10030000A0000001", "UserType": 0, "Version": 1, "Workload": wl,
         "ClientIP": "203.0.113.77", "ObjectId": "synthetic-mailbox-01", "UserId": "Actor01@lab-a.example"}
    d.update(kw); return d
w(A + "o365_audit/2026-11-30_k1796040000000000.jsonl", [
    j(mgmt(1, "2026-11-30T11:00:00", "New-InboxRule", "Exchange", 1)),
    j(mgmt(2, "2026-11-30T11:00:01", "FileDownloaded", "SharePoint", 6, ObjectId="https://lab-a.example/sites/x/doc.docx", ResultStatus=None)),
    j(mgmt(3, "2026-11-30T11:00:02Z", "MemberAdded", "MicrosoftTeams", 25, UserType=2)),
    j(mgmt(4, "2026-11-30T11:00:03", "UserLoggedIn", "AzureActiveDirectory", 15, ResultStatus="Failed", ClientIP="")),
    j(mgmt(5, "2026-11-30T11:00:04", "MailItemsAccessed", "Exchange", 50, OrganizationId=ORG_B)),   # another organization: refused
    j(mgmt(6, "2026-11-30T11:00:05", "Set-Mailbox", "Exchange", "1")),
    j(mgmt(7, "2026-11-30T11:00:06", "Set-Mailbox", "Exchange", 1, OrganizationId=None)),
    j(mgmt(8, "2026-11-30T11:00:07+01:00", "Set-Mailbox", "Exchange", 1)),
])
# ---- defender_alert (Graph security alert v2): an update is the same alert with other content
def alert(i, t, status, **kw):
    d = {"id": f"da{i:06d}", "providerAlertId": f"pa{i:06d}", "incidentId": "101", "status": status, "severity": "high", "classification": None,
         "determination": None, "serviceSource": "microsoftDefenderForOffice365", "detectionSource": "microsoftDefenderForOffice365",
         "tenantId": ORG_A, "title": "Suspicious inbox forwarding rule", "category": "Collection", "createdDateTime": t,
         "lastUpdateDateTime": t, "mitreTechniques": ["T1114.003", "T1078"], "evidence": [{"@odata.type": "#microsoft.graph.security.mailboxEvidence"}]}
    d.update(kw); return d
w(A + "defender_alert/2026-11-30_k1796050000000000.jsonl", [
    j(alert(1, "2026-11-30T12:00:00.123Z", "new")),
    j(alert(2, "2026-11-30T12:05:00Z", "new", mitreTechniques=[], severity="low")),
    j(alert(3, "2026-11-30T12:06:00Z", "new", mitreTechniques=None)),
    j(alert(4, "2026-11-30T12:07:00Z", "new", mitreTechniques="T1078")),
    j(alert(5, "2026-11-30T12:08:00Z", "new", mitreTechniques=["T1078", 7])),
])
w(A + "defender_alert/2026-11-30_k1796060000000000.jsonl", [
    j(alert(1, "2026-11-30T12:00:00.123Z", "resolved", classification="truePositive", determination="compromisedAccount", lastUpdateDateTime="2026-11-30T13:30:00Z")),
])
# ---- lab_c: a source without an organization binding; actors that are not users, and empty strings in typed fields
C = "tenants/lab_c/m365/"
def app_signin(i, t, **kw):
    d = {"id": f"si-{i:04d}", "createdDateTime": t, "appId": "app-0002", "appDisplayName": "Synthetic daemon", "servicePrincipalId": "00000003-0000-4000-8000-000000000003",
         "servicePrincipalName": "Synthetic daemon", "ipAddress": "203.0.113.90", "status": {"errorCode": 0}}
    d.update(kw); return d
w(C + "entra_signin/2026-11-30.jsonl", [
    j(wrap("ServicePrincipalSignInLogs", ORG_A, app_signin(40, "2026-11-30T09:10:00Z"))),
    j(wrap("ManagedIdentitySignInLogs", ORG_A, app_signin(41, "2026-11-30T09:10:01Z", userId="", userPrincipalName=""))),
    j(app_signin(42, "2026-11-30T09:10:02Z", userId="")),                                     # bare Graph record: the ids decide
    j(wrap("SignInLogs", ORG_A, signin(43, "2026-11-30T09:10:03Z", "actor01@lab-a.example", 0, servicePrincipalId="00000003-0000-4000-8000-000000000003"))),
    j(wrap("SignInLogs", "", signin(44, "2026-11-30T09:10:04Z", "actor01@lab-a.example", 0, isInteractive=""))),
    j(signin(45, "2026-11-30T09:10:05Z", "actor01@lab-a.example", 0, status={"errorCode": ""})),
    j(wrap("ServicePrincipalSignInLogs", ORG_A, app_signin(46, "2026-11-30T09:10:06Z", servicePrincipalId=""))),   # the category alone says it is an application
])
w(C + "o365_audit/2026-11-30.jsonl", [
    j(mgmt(40, "2026-11-30T11:10:00", "Set-Mailbox", "Exchange", 1, UserType="")),
    j(mgmt(41, "2026-11-30T11:10:01", "Set-Mailbox", "Exchange", "")),
])
w(C + "defender_alert/2026-11-30.jsonl", [
    j(alert(40, "2026-11-30T12:10:00Z", "new", mitreTechniques="", title="one\u2028record")),
    j(alert(41, "2026-11-30T12:10:01Z", "new")),
])
# ---- path refusals
w("untenanted/m365/entra_signin/x.jsonl", [j(signin(30, "2026-11-30T08:15:22Z", "a@x.example", 0))])
w("tenants/Lab-A/m365/entra_signin/x.jsonl", [j(signin(31, "2026-11-30T08:15:22Z", "a@x.example", 0))])
w("tenants/lab_a/m365/teams_chat/x.jsonl", [j({"id": "1"})])
w("tenants/lab_a/other/entra_signin/x.jsonl", [j({"id": "1"})])
