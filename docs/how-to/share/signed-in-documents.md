# Enable documents for signed-in users

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-file-document-outline: flowdash.yaml</span>
</div>

<p class="lead">Configure a multi-user document library under <code>documents:</code> in <code>flowdash.yaml</code> with approved folder roots, uploads, collection sharing, trash recovery and retention.</p>

!!! note "Before you start"
    By default a project has no document library. You need a dedicated Linux host with rootless Podman and a pinned parser image (see [Run a hosted PDF queue](hosted-pdf-queue.md)) plus Panel OAuth with individual accounts and stable, unique user IDs (see [Sign in and share](sign-in.md)). For single-user local PDF chat without sign-in, use [`lumen serve --documents`](../../get-started/documents.md) instead.

## Configure the `documents:` section

Add a `documents:` section to `flowdash.yaml`, replacing the paths, accounts and 64-character Podman image ID. Keep `flowdash.yaml` and all input roots under operator control, use a unique `project_id` per library, and put `storage` on private local disk outside every input folder and static mount (including any served by a reverse proxy).

```yaml title="flowdash.yaml"
general:
  admins: ["auth:alice"]

documents:
  project_id: reports
  storage: /var/lib/lumen/private
  image: "<64 lowercase hex characters from podman image inspect>"
  roots:
    annual: /mnt/approved/reports
  limits: {max_bytes: 10485760, pages: 500}
  access:
    allow_users: [alice]
    allow_groups: [finance]
    deny_users: [former-account]
  uploads: false
  retention_days: 30
  assistant_models: []
```

`documents.access` requires an explicit allowlist (`allow_users` or `allow_groups`). A shared password, a local system account or an admin link alone cannot identify a document owner.

Serve the project with your Panel OAuth options in a single Tornado process:

```bash
lumen serve flowdash.yaml \
  --oauth-provider google \
  --oauth-redirect-uri "https://docs.example.com/login" \
  --allow-websocket-origin docs.example.com \
  --use-xheaders
```

At startup, `lumen serve` checks Podman and refuses session reuse, warmup, reload, extra threads (`--num-threads`), multiple processes (`--num-procs`), Panel's admin dashboard (`--admin`), session history, REST endpoints and plugins. Only `general`, `permissions`, `theme`, `users` and `documents` can appear in a documents project file, so serve SQL data sources and table uploads in a separate app.

## Allow document uploads

Document uploads are off by default (`uploads: false`) and are separate from table uploads. Set `documents.uploads: true` to allow admins only, or pass a mapping to set limits or allow specific groups:

```yaml title="flowdash.yaml (excerpt)"
documents:
  uploads:
    groups: [finance]
    max_bytes: 4194304
    quota_bytes: 104857600
```

- Omit `groups` to keep uploads admin-only. When `groups` is listed, even admins must belong to one of those groups.
- `max_bytes` defaults to 4 MiB (`4194304`) and cannot exceed 4 MiB. A lower `limits.max_bytes` still applies.
- `quota_bytes` defaults to 100 MiB (`104857600`) per user and counts pending uploads and retained versions in upload collections, including trash. Synced folders and connected remote sources do not count toward this quota.
- Project `access:` rules still apply to every uploader.

## Browse files and connect approved roots

Open **Data > Documents** (`/data/documents`) to browse the files you can read and filter by name, collection, type or status. **Direct** means the file has no saved index; opening a **Ready** PDF shows its indexed text by page with its version and character offsets. With `panel-pdf` installed and the [PDF range endpoint](hosted-pdf-queue.md#serve-pdf-ranges-to-a-viewer) active, Data also displays the original PDF. While a replacement is indexing or if it fails, readers keep access to the last good version unless access was withdrawn.

As a named admin, choose **Connect folder**, pick an approved root alias from `documents.roots` and optionally enter a relative subfolder and comma-separated filename globs (such as `Report*.pdf, Summary*.PDF`). Choose **Estimate** to count matching files and bytes without reading content, pick a manual, hourly, daily or weekly schedule, and select **Start sync**.

Each connection creates a private collection. Discovery pauses for confirmation above 10,000 files or 25 GiB. Only the collection's admin owner sees the queue and can pause, resume, cancel or retry it:

- Opening a queued file prioritizes it.
- **Retry failed** retries only the failed files from that scan; use **Sync now** when files on disk have changed.
- Pausing keeps the checkpoint across restarts. Closing the page stops progress updates, not the sync.

## Share collections and individual files

Only current admins with read access can change sharing or manage assistant access. An owner who loses the admin role keeps their stored read grant but can no longer change these settings.

Select a collection or open a file in **Data > Documents**, then choose **Collection access**:

- Enter one exact sign-in ID per line under **Reader IDs** (leave empty for owner only). An admin cannot remove their own grant while editing.
- Toggle **Allow assistant access** (off by default) to let authorized readers pick this collection in Ask when an approved model is listed under `documents.assistant_models`.

<figure class="lumen-figure" markdown>
![Collection access panel in Data Documents showing Owner alice, Reader IDs with bob, Allow assistant access switched on, Effective access summary and Save access button](../../assets/images/share/collection-access-light.webp#only-light){ .lumen-shot }
![Collection access panel in Data Documents showing Owner alice, Reader IDs with bob, Allow assistant access switched on, Effective access summary and Save access button](../../assets/images/share/collection-access-dark.webp#only-dark){ .lumen-shot }
<figcaption>Collection access in Data &gt; Documents previews the effective readers, assistant status and inherited project rules before saving.</figcaption>
</figure>

To narrow one file inside a shared collection, open **Document access**, clear **Use collection settings** and pick a subset of the collection's readers (or leave the list empty to make the file private). A document can also turn off **Allow assistant access** even while the collection allows it; readers can still preview the file.

Saving a change stops outstanding work under the previous permissions and refreshes other open tabs. The scheduler restarts interrupted folder scans under the new permissions (including manual scans); if a restarted scan exceeds the discovery limit, choose **Confirm large sync** again. A permission change cannot recall content a reader has already received.

## Remove files, recover from trash and set retention

Admins with read access can remove files. Group uploaders can also remove files from their own upload destinations and use **Trash > Purge** to free quota space.

Choose **Remove** and confirm to withdraw a file and its indexed text:

- For connected folders, the original file on disk stays in place. Sync compares the file's content digest against the bytes at removal even after trash expires, so renaming the file, changing its permissions or touching its timestamps does not re-import it. Editing its contents imports a new document under the collection's settings; you can purge the old copy, but you cannot restore it over the replacement. If the file was unreadable at removal or an older database has no digest, the first successful scan records the contents without importing the file.
- In **Trash**, admins with access can choose **Restore privately** or **Purge**. Only admins can restore files. Restoring creates a private version with assistant access off, old citations stay unavailable, and restoring a synced file requires the same readable upstream file and bytes (sync the folder again to rebuild its index). If the owner is another user, they must still be a named admin whose access can be verified without group claims.
- Set `documents.retention_days` (default `30`, valid `0` to `36500`) to control the recovery window for future removals and replacements. Setting `0` disables recovery. Reopen the session after changing this setting. Existing recovery deadlines do not change, and the server cleans up unreferenced files on startup and every five minutes.

## Restrict collections and schedule sync in YAML

Once a collection or document exists, you can layer YAML access rules and server-side folder schedules onto its 32-character hex ID under `documents:`:

```yaml title="flowdash.yaml (excerpt)"
documents:
  collections:
    "0123456789abcdef0123456789abcdef": {allow_groups: [finance]}
  documents:
    "fedcba9876543210fedcba9876543210": {deny_users: [bob]}
  schedule:
    "0123456789abcdef0123456789abcdef": {root: annual, seconds: 3600}
```

Project, collection and document rules all apply together, and explicit denials override admin access. Reopen a session after a policy or group change; changing `storage`, `roots`, `image`, `limits` or `project_id` requires a server restart.

The server checks schedules every 30 seconds and continues folder syncs after the browser tab closes. Because a detached job cannot verify group claims, both scheduled and manual syncs require an owner named as `auth:` in `general.admins` and project rules without `deny_groups`.

## Manage document sessions from Python

When `app.editor.context["lumen.document_session"]` is present, server-side integrations can interact with the session's scoped handle:

- `session.list()` returns file metadata visible to that session.
- `session.create_collection()` creates a private collection for an admin, though an admin cannot read another person's private files (pass `delegated=True` for owner-only collections backed by delegated credentials).
- `session.set_policy(collection_id, Policy(readers=frozenset({"bob"})))` updates collection sharing using `lumen.documents.policy.Policy`.
- `session.for_assistant(model, consent=True)` returns an assistant reader only when `model` is listed in `documents.assistant_models`, the user has assistant permission and `assistant=True` is set on every applicable stored policy.
- Call `session.sync(collection_id)` on the server event loop, and call `session.progress(collection_id)` or `session.cancel(collection_id)` on the owner's handle. Cancellation stops the current scan without disabling future scheduled runs.

When embedding the app with `build_project_routes`, pass every static directory as `static_roots=...`, then call `await service.start()` on the server loop after forking and `await service.close()` on shutdown, where `service = project.context["lumen.document_service"]`. Do not share sessions or mount an unrestricted SQL engine alongside a documents app.

!!! flowdash "In FlowDash's docs"
    Sign-in gates, private chat boundaries and project-file security are covered in FlowDash's docs. See [Security Model](https://panel-extensions.github.io/panel-flowdash/trust/security-model/), [Data Handling](https://panel-extensions.github.io/panel-flowdash/trust/data-handling/) and [Sign In with Google and Invite People](https://panel-extensions.github.io/panel-flowdash/how-to/sign-in-and-invite/).
