import asyncio
import unittest

import httpx

from scrape import OrgConfig, scrape_org


class SelectedRepos(unittest.IsolatedAsyncioTestCase):
    async def test_only_selected_public_repos_are_included_with_all_their_files(self):
        requests = []

        def metadata(request):
            requests.append(request.url.path)
            repo = request.url.path.removeprefix("/api/models/")
            return httpx.Response(
                200,
                json={
                    "id": repo,
                    "private": repo == "publisher/now-private",
                    "sha": "a" * 40,
                    "siblings": [
                        {"rfilename": "Q4_K_M.gguf", "size": 20},
                        {"rfilename": "Q8_0.gguf", "size": 40},
                        {"rfilename": "mmproj.gguf", "size": 5},
                    ],
                },
            )

        org = OrgConfig.from_raw({"name": "publisher", "repos": ["popular", "now-private"]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(metadata)) as client:
            models, skipped = await scrape_org(client, org, detail_sem=asyncio.Semaphore(2))

        self.assertCountEqual(
            requests, ["/api/models/publisher/popular", "/api/models/publisher/now-private"]
        )
        self.assertEqual(skipped, 1)
        self.assertEqual(
            [(m["model_name"], m["num_quants"], m["num_mmproj"]) for m in models],
            [("publisher/popular", 2, 1)],
        )
