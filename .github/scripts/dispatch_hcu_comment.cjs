const { GITHUB_API_URL, GITHUB_REPOSITORY, GH_TOKEN, PR_NUMBER, COMMENT_ID } = process.env;
const command = '/hcu-test full';
const isPositiveInteger = (value) => /^[1-9]\d*$/.test(value ?? '');

async function api(path, options) {
    const response = await fetch(`${GITHUB_API_URL}/repos/${GITHUB_REPOSITORY}${path}`, {
        ...options,
        headers: {
            Accept: 'application/vnd.github+json',
            Authorization: `Bearer ${GH_TOKEN}`,
            'Content-Type': 'application/json',
            'X-GitHub-Api-Version': '2022-11-28',
        },
    });
    if (!response.ok) {
        const { message } = await response.json().catch(() => ({}));
        throw new Error(`GitHub API returned ${response.status}${message ? ` (${message})` : ''}.`);
    }
    return response.status === 204 ? undefined : response.json();
}

async function main() {
    if (!isPositiveInteger(PR_NUMBER) || !isPositiveInteger(COMMENT_ID)) {
        throw new Error('A valid pull request number and comment ID are required.');
    }
    const comment = await api(`/issues/comments/${COMMENT_ID}`);
    if (comment.issue_url !== `${GITHUB_API_URL}/repos/${GITHUB_REPOSITORY}/issues/${PR_NUMBER}` ||
        comment.body !== command || comment.user?.type !== 'User') {
        console.log('The comment does not match the HCU full test command on this pull request.');
        return;
    }

    const author = await api(`/collaborators/${encodeURIComponent(comment.user.login)}/permission`);
    if (!['admin', 'maintain', 'write'].includes(author.permission)) {
        console.log('The comment author does not have write access.');
        return;
    }

    const pull = await api(`/pulls/${PR_NUMBER}`);
    if (pull.state !== 'open' || pull.base.repo.full_name !== GITHUB_REPOSITORY ||
        pull.head.repo?.full_name !== GITHUB_REPOSITORY) {
        console.log('This trial only dispatches tests for open pull requests within the repository.');
        return;
    }
    const head = pull.head.sha;
    if (!/^[a-f0-9]{40}$/.test(head)) throw new Error('Invalid pull request head SHA.');

    await api('/actions/workflows/pr-test-hcu.yml/dispatches', {
        method: 'POST',
        body: JSON.stringify({
            ref: pull.base.ref,
            inputs: { 'pr-number': PR_NUMBER, 'pr-head-sha': head },
        }),
    });
    console.log(`Dispatched HCU full tests for PR #${PR_NUMBER} at ${head} against ${pull.base.ref}.`);
}

main().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
});
