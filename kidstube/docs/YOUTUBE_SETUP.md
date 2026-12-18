# YouTube Data API v3 Setup & Publishing Guide (`kidstube`)

Complete beginner, click-by-click guide to connecting your **Pipo & Friends** YouTube channel (`youtube_api` provider) on macOS with **Private + Made-for-Kids** upload guardrails.

---

## 1. Verified YouTube Data API v3 Quota & Field Notes

Verified against the current Google Developers YouTube Data API v3 documentation:

| Method / Field | Verified Cost / Behavior | Default in `config/settings.yaml` |
| --- | --- | --- |
| **`videos.insert`** | **1 unit per call** in a dedicated **100 calls/day** *Video Uploads* bucket (separate from the 10,000-unit general pool; older docs quoted 1,600 units). | `daily_upload_cap: 3` (local safety ceiling) |
| **`thumbnails.set`** | **50 units** per call (general 10,000/day pool). Requires a **phone-verified** YouTube channel; if unverified, `kidstube` logs a warning and continues without failing the video upload. | `enable_thumbnail_upload: true` |
| **`captions.insert`** | **400 units** per call (general 10,000/day pool). Burned-in captions are already rendered directly onto the MP4 video frames. | `enable_caption_track_upload: false` |
| **`status.containsSyntheticMedia`** | Supported boolean field in `videos.insert` and `videos.update` (`part=status`). Discloses AI-generated/altered media to YouTube; echoed in write responses. | `contains_synthetic_media: true` (set `true` on every upload) |
| **`status.selfDeclaredMadeForKids`** | Required boolean COPPA declaration in `status`. | `true` (hard-enforced; refused if `false`) |
| **`status.privacyStatus` + `publishAt`** | `publishAt` (ISO 8601 UTC) requires `privacyStatus: "private"` and a future timestamp. | `privacyStatus: "private"` always |

> **Note on API compliance audits & private-only locks:** Under current YouTube Data API policy, projects operating within their default quota (100 `videos.insert` calls/day, 10,000 general units/day) are not automatically restricted to private-only viewing unless specifically flagged or requesting higher quota. If you request additional quota or your project is restricted/contacted for an audit, see the [Compliance Audit](#5-compliance-audit--quota-extension-process) section below.

---

## 2. YouTube Channel Preparation (Do This First)

1. **Create (or switch to) the "Pipo & Friends" channel**
   - Sign in at [youtube.com](https://www.youtube.com) -> click your profile avatar (top right) -> **Switch account** or **Settings -> Add or manage your channel(s) -> Create a channel**.
   - Name the channel **`Pipo & Friends`**.
2. **Set the channel default to Made for Kids**
   - Open [YouTube Studio](https://studio.youtube.com).
   - Click **Settings** (left sidebar, gear icon) -> **Channel** -> **Advanced settings**.
   - Under **"Do you want to set your channel as made for kids?"**, choose **"Yes, set this channel as made for kids. I mostly upload content that's made for kids."**
   - Click **Save**.
3. **Verify your phone number (required for custom thumbnails)**
   - Visit [youtube.com/verify](https://www.youtube.com/verify) while signed into the **Pipo & Friends** channel (or YouTube Studio -> **Settings -> Channel -> Feature eligibility -> Intermediate features -> Verify phone number**).
   - Pick your country, choose SMS or voice call, and submit the 6-digit code.
   - Until this step is complete, `thumbnails.set` will skip with a warning and YouTube will auto-pick a frame.

---

## 3. Google Cloud Project & Desktop OAuth Setup (Click by Click)

1. **Create a Google Cloud Project**
   - Go to [console.cloud.google.com](https://console.cloud.google.com/).
   - Click the project dropdown in the top-left bar -> click **New Project**.
   - Project name: `pipo-and-friends-uploader` (or similar) -> click **Create**.
   - Make sure the new project is selected in the top-left dropdown.
2. **Enable YouTube Data API v3**
   - In the left menu (☰), go to **APIs & Services -> Library**.
   - Search for **`YouTube Data API v3`**.
   - Click **YouTube Data API v3** -> click **Enable**.
3. **Configure OAuth Consent Screen**
   - In the left menu, go to **Google Auth platform** (or **APIs & Services -> OAuth consent screen**).
   - Click **Get started** / **Configure Consent Screen**:
     - **App name:** `Pipo & Friends Studio Uploader`
     - **User support email:** your Google email address
     - **Audience / User Type:** choose **External** -> **Create / Next**
     - **Developer contact information:** your Google email address -> **Save and Continue**
   - **Publishing Status (`Testing` vs `Production`):**
     - New External apps start in **`Testing`** mode.
     - Go to **Audience** (or **OAuth consent screen -> Test users**) -> click **+ Add users** -> enter the exact Google email address that owns the **Pipo & Friends** YouTube channel -> **Save**.
     - **Important 7-day token rule:** While the app stays in **`Testing`**, Google invalidates OAuth refresh tokens every **7 days** (`invalid_grant`). When that happens, simply run `kidstube youtube auth` again.
     - *(Optional convenience for personal single-account use)* If you prefer not to re-authenticate weekly, open **Audience** -> click **Publish App** -> confirm pushing to **In production** (you do **not** submit for Google OAuth verification if only your own channel uses it; during `youtube auth`, just click through the "unverified app" warning once).
   - **Scopes:**
     - Go to **Data Access** (or **Scopes -> Add or remove scopes**).
     - Add **ONLY** these two minimal scopes requested by `kidstube`:
       - `https://www.googleapis.com/auth/youtube.upload`
       - `https://www.googleapis.com/auth/youtube.readonly`
     - Save and Continue.
4. **Create Desktop OAuth Client ID**
   - Go to **Clients** (or **APIs & Services -> Credentials**) -> click **+ Create credentials -> OAuth client ID**.
   - **Application type:** choose **Desktop app** (NOT Web application).
   - **Name:** `kidstube-mac-desktop` -> click **Create**.
   - In the confirmation dialog, click **Download JSON**.
5. **Save `client_secret.json` OUTSIDE the Git repository**
   Run these exact commands in macOS Terminal (replace `~/Downloads/client_secret_*.json` with your downloaded filename):
   ```bash
   mkdir -p ~/.kidstube/youtube
   chmod 700 ~/.kidstube/youtube
   cp ~/Downloads/client_secret_*.json ~/.kidstube/youtube/client_secret.json
   chmod 600 ~/.kidstube/youtube/client_secret.json
   ```
   > **Never** move or copy `client_secret.json` or `token.json` into the repository folder. Both paths are also listed in `.gitignore` as a second safety net.

---

## 4. Install `[youtube]` Dependencies, Authorize, and Upload

From `~/Projects/pipo-and-friends/kidstube`:

```bash
source .venv/bin/activate

# 1. Install lightweight Google OAuth/YouTube API client deps (stays optional for Kaggle)
pip install -e ".[youtube]"

# 2. Switch local Mac config/env to youtube_api (keep settings.kaggle.yaml as mock!)
# Edit .env and set: YOUTUBE_PROVIDER=youtube_api
```

Then run the verification -> dry-run -> private upload sequence:

```bash
# 3. Sign in via browser Desktop OAuth flow (writes ~/.kidstube/youtube/token.json with chmod 600)
kidstube youtube auth
# Optional: also grant yt-analytics.readonly for Phase 6 analytics ingestion
# (enable "YouTube Analytics API" in Google Cloud Library first):
# kidstube youtube auth --analytics

# 4. Verify connected YouTube channel matches "Pipo & Friends"
kidstube youtube whoami

# 5. Run full diagnostics (permissions, refresh token, API reachable, Made-for-Kids, daily cap)
kidstube youtube doctor

# 6. Clear review/safety flags if needed and approve your video in review UI or CLI:
# For flagged fun_fact/quiz videos after inspecting & verifying facts:
kidstube review --approve 1
kidstube review --approve 2 --clear-safety-flag

# 7. Exact request-body dry-run (runs EVERY refusal guardrail, uploads NOTHING):
kidstube publish --video-id 1 --dry-run

# 8. Real Private + Made-for-Kids + synthetic-media disclosed upload:
kidstube publish --video-id 1

# 9. Or schedule a Private release at a specific UTC time (`privacyStatus` stays `private`):
kidstube publish --video-id 2 --schedule 2026-12-20T09:00:00Z

# 10. Explicit immediate Public upload (default stays 'private'; Made-for-Kids + AI disclosure stay true):
kidstube publish --video-id 3 --public

# 11. Check upload & YouTube processing status:
kidstube youtube status
```

---

## 5. Compliance Audit & Quota Extension Process

If you need higher daily API quota (>100 `videos.insert` calls/day or >10,000 general units/day), or if your Google Cloud project gets locked to private-only uploads:

1. Ensure the channel is genuinely **Made-for-Kids compliant**, 100% original IP, and follows the [YouTube API Services Terms of Service](https://developers.google.com/youtube/terms/api-services-terms-of-service).
2. Review Google's [Quota and Compliance Audits Guide](https://developers.google.com/youtube/v3/guides/quota_and_compliance_audits).
3. Complete and submit the official **YouTube API Services - Audit and Quota Extension Form** (`https://support.google.com/youtube/contact/yt_api_form`), attaching your Google Cloud Project number, a description of your private studio uploader workflow (human-in-the-loop review queue before upload), and screencasts showing `/review` + `kidstube publish --dry-run`.

---

## 6. Troubleshooting Table

| Error / Symptom | Root Cause | Exact Fix |
| --- | --- | --- |
| **`access_denied`** (Error 403 during browser login) | OAuth app is in `Testing` status and your Google account email was not added under **Test users**, or wrong Google account clicked in the chooser. | Add your channel owner email in Google Cloud Console -> **Google Auth platform -> Audience -> Test users**, click Save, and re-run `kidstube youtube auth`. |
| **`Google hasn't verified this app`** warning screen | Normal warning for External OAuth apps that have not completed public Google verification (expected for a personal single-channel uploader). | Confirm the app name matches yours -> click **Advanced** (bottom left) -> click **Go to Pipo & Friends Studio Uploader (unsafe)** -> tick permissions -> **Continue**. |
| **`invalid_grant`** / Token expired or revoked | OAuth app is in `Testing` mode so refresh tokens expire every **7 days**, or token was revoked in Google Account security settings. | Re-run `kidstube youtube auth` (or publish app to **In production** in Google Cloud Audience for personal use). |
| **`quotaExceeded`** (HTTP 403) | Daily 100-call upload bucket or 10,000-unit general quota exhausted (e.g., excessive retries or `captions.insert` enabled). | Wait for quota reset at **midnight Pacific Time (PT)**; keep `enable_caption_track_upload: false` and `daily_upload_cap: 3` in `config/settings.yaml`. |
| **`uploadLimitExceeded`** (HTTP 403) | Channel hit YouTube's per-channel daily upload throttle (strict on brand-new channels). | Wait 24 hours, enable Intermediate features (`youtube.com/verify`), and keep `daily_upload_cap: 3`. |
| **Uploads forced `private` even after Studio/API changes** | Legacy/unverified API project compliance restriction locking API uploads to private viewing until audited, OR local `kidstube` safety guardrail keeping uploads `private`. | Note `kidstube` keeps API uploads `private` (or `private` + `publishAt`) intentionally! If YouTube locks Studio visibility changes for unverified API projects, submit the **YouTube API Services - Audit and Quota Extension Form**. |
| **Thumbnail error / skipped (`403`)** | Target YouTube channel has not completed SMS/voice phone verification (`youtube.com/verify`). | Video still uploads safely; verify the channel phone number at `https://www.youtube.com/verify` for future custom thumbnails. |
| **`Missing optional [youtube] dependencies`** | `google-api-python-client` / `google-auth-oauthlib` not installed in `.venv`. | Run `pip install -e ".[youtube]"` inside `kidstube/.venv`. |
