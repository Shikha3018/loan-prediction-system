const form = document.getElementById('loanForm');
const loading = document.getElementById('loading');
const resultContainer = document.getElementById('resultContainer');

form.addEventListener('submit', async (e) => {
    e.preventDefault();
    resultContainer.classList.remove('show');
    loading.classList.add('show');

    const formData = new FormData(form);
    const data = Object.fromEntries(formData.entries());

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        const result = await response.json();
        loading.classList.remove('show');

        if (result.success) displayResult(result);
        else alert('Error: ' + result.message);

    } catch (error) {
        loading.classList.remove('show');
        alert('Error connecting to server: ' + error.message);
    }
});

function displayResult(result) {
    const isApproved = result.prediction === 'Approved';

    resultContainer.className =
        'result-container show ' + (isApproved ? 'result-approved' : 'result-rejected');

    document.getElementById('resultIcon').textContent = isApproved ? '✅' : '❌';
    document.getElementById('resultTitle').textContent = result.prediction;
    document.getElementById('resultProbability').textContent =
        `Probability: ${(result.probability * 100).toFixed(1)}%`;
    document.getElementById('resultMessage').textContent = result.message;
}

form.addEventListener('reset', () => {
    resultContainer.classList.remove('show');
});
