import { setPipelineResult } from './pipeline.js';

const form = document.querySelector('#measure-form');
const photoInput = document.querySelector('#photo');
const measureButton = document.querySelector('#measure-button');
const sampleButton = document.querySelector('#sample-button');
const statusMessage = document.querySelector('#measurement-status');
const resultsHeading = document.querySelector('#results-heading');
const results = document.querySelector('#results');
const calibration = document.querySelector('#calibration');
const objectCount = document.querySelector('#object-count');
const cvTime = document.querySelector('#cv-time');
const browserTime = document.querySelector('#browser-time');
const annotatedPhoto = document.querySelector('#annotated-photo');
const resultSource = document.querySelector('#result-source');
const table = document.querySelector('#measurements-table');
const rows = document.querySelector('#measurement-rows');

let activeRequest;

function setStatus(message, isError = false) {
    statusMessage.textContent = message;
    statusMessage.classList.toggle('error', isError);
}

function setBusy(isBusy) {
    measureButton.disabled = isBusy;
    sampleButton.disabled = isBusy;
}

function clearResults(errorMessage = '') {
    results.hidden = true;
    calibration.hidden = true;
    annotatedPhoto.removeAttribute('src');
    rows.replaceChildren();
    setPipelineResult(null, { errorMessage });
}

function focusResults() {
    resultsHeading.focus();
    if (window.matchMedia('(max-width: 48rem)').matches) {
        resultsHeading.scrollIntoView({ block: 'start' });
    }
}

function showError(message) {
    clearResults(message);
    setStatus(message, true);
    focusResults();
}

function resetMeasurement(message) {
    activeRequest?.abort();
    activeRequest = undefined;
    clearResults();
    setBusy(false);
    setStatus(message);
}

function renderResults(result, isSample) {
    objectCount.textContent = result.count;
    cvTime.textContent = `${result.cv_time_ms.toFixed(1)} ms`;
    browserTime.textContent = '…';
    calibration.textContent = `Calibrated · ${result.pixels_per_mm} px/mm`;
    calibration.hidden = result.calibration_status !== 'calibrated';
    resultSource.textContent = isSample ? 'Coaster example' : 'Uploaded photograph';

    for (const object of result.objects) {
        const row = rows.insertRow();
        row.insertCell().textContent = object.id;
        row.insertCell().textContent = object.length_mm.toFixed(1);
        row.insertCell().textContent = object.width_mm.toFixed(1);
    }
    table.hidden = result.count === 0;
    results.hidden = false;
    setPipelineResult(result, { isSample });

    let message = result.count === 0
        ? 'No objects found. Place separate dark objects in the centre of the sheet.'
        : 'Length and width are the sides of each orange box.';
    if (isSample) message = 'Compare the orange box with the ruler reading of 97 × 97 mm.';
    if (result.border_touching_count > 0) {
        const count = result.border_touching_count;
        message += count === 1
            ? ' One region touches the crop edge and was excluded.'
            : ` ${count} regions touch the crop edge and were excluded.`;
    }
    setStatus(message);
}

async function measurePhoto(file) {
    activeRequest?.abort();
    const request = new AbortController();
    activeRequest = request;
    const { signal } = request;
    const isSample = !file;
    clearResults();
    setBusy(true);
    setStatus(isSample ? 'Loading the coaster example…' : 'Measuring the photograph…');

    try {
        if (isSample) {
            const sample = await fetch(sampleButton.querySelector('img').src, { signal });
            if (!sample.ok) throw new Error('Sample could not be loaded');
            file = await sample.blob();
            setStatus('Measuring the coaster example…');
        }

        const startedAt = performance.now();
        const body = new FormData();
        body.append('image', file, isSample ? 'coaster.png' : file.name);
        const response = await fetch(form.action, { method: 'POST', body, signal });
        const result = await response.json().catch(() => null);
        if (signal.aborted) return;
        if (!response.ok || !result) {
            showError(result?.error?.message ?? 'The server could not process the photo. Try again.');
            return;
        }

        annotatedPhoto.src = result.annotated_image;
        await annotatedPhoto.decode();
        if (signal.aborted) return;
        renderResults(result, isSample);
        // Wait for the browser to paint the results after decoding the image.
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (signal.aborted) return;
        browserTime.textContent = `${(performance.now() - startedAt).toFixed(1)} ms`;
        focusResults();
    } catch {
        if (signal.aborted) return;
        showError('Could not show the measurement. Check that the local app is running and try again.');
    } finally {
        if (activeRequest === request) {
            activeRequest = undefined;
            setBusy(false);
        }
    }
}

form.addEventListener('submit', event => {
    event.preventDefault();
    measurePhoto(photoInput.files[0]);
});

form.addEventListener('reset', () => resetMeasurement('Choose a photo or try the coaster example.'));
photoInput.addEventListener('change', () => resetMeasurement(photoInput.files.length
    ? 'Photo selected. Select Measure photo to continue.'
    : 'Choose a photo or try the coaster example.'));
sampleButton.addEventListener('click', () => {
    photoInput.value = '';
    measurePhoto();
});
