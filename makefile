# Extract current version and increment dev number
.PHONY: get-version
get-version:
	@powershell -Command "$${ErrorActionPreference} = 'Stop'; \
		$$cargo = Get-Content Cargo.toml -Raw; \
		$$pyproj = Get-Content pyproject.toml -Raw; \
		if ($$cargo -match 'version\s*=\s*\"(\d+\.\d+\.\d+)-dev-(\d+)\"') { \
			$$base = $$Matches[1]; \
			$$dev_num = [int]$$Matches[2]; \
			$$new_num = $$dev_num + 1; \
			$$new_version = \"$${base}-dev-$$('{0:D2}' -f $$new_num)\"; \
			$$cargo = $$cargo -replace 'version\s*=\s*\"\d+\.\d+\.\d+-dev-\d+\"', \"version = `\"$$new_version`\"\"; \
			$$pyproj = $$pyproj -replace 'version\s*=\s*\"\d+\.\d+\.\d+-dev-\d+\"', \"version = `\"$$new_version`\"\"; \
			Set-Content -Path Cargo.toml -Value $$cargo -NoNewline; \
			Set-Content -Path pyproject.toml -Value $$pyproj -NoNewline; \
			echo \"Bumped version to $$new_version\"; \
		} else { \
			echo \"Error: Version pattern not found or incorrect format\"; \
			exit 1; \
		}"

# Development build with automatic version bump
dev: get-version
	uv run maturin develop

# Test build with automatic version bump
test: get-version
	uv run maturin develop
	uv run test.py

# Show current version
version:
	@powershell -Command "$$version = (Select-String -Path Cargo.toml -Pattern 'version = \"(.+)\"' | Select-Object -First 1).Matches.Groups[1].Value; echo $$version"

# Clean build artifacts and reset dev version
clean:
	cargo clean
	@powershell -Command "$${ErrorActionPreference} = 'Stop'; \
		$$cargo = Get-Content Cargo.toml -Raw; \
		$$pyproj = Get-Content pyproject.toml -Raw; \
		if ($$cargo -match 'version\s*=\s*\"(\d+\.\d+\.\d+)-dev-\d+\"') { \
			$$base_version = \"$${Matches[1]}-dev-01\"; \
			$$cargo = $$cargo -replace 'version\s*=\s*\"\d+\.\d+\.\d+-dev-\d+\"', \"version = \`\"$$base_version\`\"\"; \
			$$pyproj = $$pyproj -replace 'version\s*=\s*\"\d+\.\d+\.\d+-dev-\d+\"', \"version = \`\"$$base_version\`\"\"; \
			Set-Content -Path Cargo.toml -Value $$cargo -NoNewline; \
			Set-Content -Path pyproject.toml -Value $$pyproj -NoNewline; \
			echo \"Reset version to $$base_version\"; \
		} else { \
			echo \"Error: Version pattern not found or incorrect format\"; \
			exit 1; \
		}"