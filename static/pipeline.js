const stages = [
    {
        key: 'original', title: 'Original',
        description: 'The photograph becomes a grid of colour pixels. VisionMeasure corrects the photo orientation and scales large images before looking for the sheet.',
        parameters: result => [['Processed image size', pixelSize(result.pipeline.original_size_px)]],
    },
    {
        key: 'marker_detection', title: 'Marker detection',
        description: 'OpenCV reads the black-and-white pattern of each ArUco marker to identify it and determine its rotation. The orange dots mark the four outer corners used to align the sheet.',
        parameters: result => [['Detected marker IDs', result.detected_ids.join(', ')]],
    },
    {
        key: 'perspective_correction', title: 'Perspective correction',
        description: 'A homography maps the four chosen corners to a top-down rectangle at a known scale. The orange outline marks the crop used from this point on. Lens distortion and height above the sheet can affect measurements.',
        parameters: result => [
            ['Scale', `${result.pixels_per_mm} px/mm`],
            ['Rectified reference area', pixelSize(result.pipeline.rectified_size_px)],
            ['Crop inset per side', `${result.pipeline.crop_inset_mm} mm`],
        ],
    },
    {
        key: 'greyscale', title: 'Greyscale',
        description: 'OpenCV combines the three colour channels into one brightness value per pixel. The following stages use the same cropped region.',
        parameters: result => [['Measurement crop', pixelSize(result.pipeline.region_size_px)]],
    },
    {
        key: 'filtering', title: 'Filtering',
        description: 'A Gaussian blur replaces each pixel with a weighted average of nearby pixels. Neighbours closer to the centre count more. This smooths small brightness variations before thresholding.',
        parameters: result => [['Gaussian kernel', pixelSize(result.pipeline.gaussian_kernel)]],
    },
    {
        key: 'segmentation', title: 'Segmentation',
        description: 'Otsu chooses the brightness threshold that minimises variation within the two groups of pixels. The inverted mask makes dark objects white and the background black. One threshold works best with even lighting.',
        parameters: result => [['Otsu threshold', result.pipeline.otsu_threshold]],
    },
    {
        key: 'contours', title: 'Contours',
        description: 'OpenCV traces outer boundaries, so a washer counts as one object. Tiny regions are filtered out. Green outlines show kept contours and orange marks regions excluded at the crop edge. Touching objects may merge.',
        parameters: result => [
            ['Minimum contour area', `${result.pipeline.min_contour_area_px2} px² (${result.pipeline.min_contour_area_mm2} mm²)`],
            ['Regions excluded at the crop edge', result.border_touching_count],
        ],
    },
    {
        key: 'measurement', title: 'Measurement',
        description: 'OpenCV fits the smallest rotated rectangle that encloses each kept contour. Its longer and shorter sides give the length and width. Dividing by the calibration scale converts those sides from pixels to millimetres.',
        parameters: result => [['Scale', `${result.pixels_per_mm} px/mm`], ['Objects measured', result.count]],
    },
];

const tabs = [...document.querySelectorAll('.view-tabs [role="tab"]')];
const measureTab = document.querySelector('#measure-tab');
const pipelineTab = document.querySelector('#pipeline-tab');
const pipelineView = document.querySelector('#pipeline-view');
const emptyView = document.querySelector('#pipeline-empty');
const pipelineStatus = document.querySelector('#pipeline-status');
const pipelineSource = document.querySelector('#pipeline-source');
const content = document.querySelector('#pipeline-content');
const stageNav = document.querySelector('#stage-nav');
const stagePicker = document.querySelector('#stage-picker');
const previous = document.querySelector('#previous-stage');
const next = document.querySelector('#next-stage');
const stageTitle = document.querySelector('#stage-title');
const stageImage = document.querySelector('#stage-image');
const stageCaption = document.querySelector('#stage-caption');
const stageDescription = document.querySelector('#stage-description');
const stageMetadata = document.querySelector('#stage-metadata');
const stageImages = document.querySelector('#stage-images');
const compareOption = document.querySelector('#compare-option');
const compareToggle = document.querySelector('#compare-toggle');
const comparison = document.querySelector('#original-comparison');
const comparisonImage = document.querySelector('#comparison-image');
const example = document.querySelector('#worked-example');
const workedObject = document.querySelector('#worked-object');
const workedValues = document.querySelector('#worked-values');
const workedLength = document.querySelector('#worked-length');
const workedWidth = document.querySelector('#worked-width');

let currentResult = null;
let stageIndex = 0;

function pixelSize(dimensions) {
    return `${dimensions.join(' × ')} px`;
}

function showView(selectedTab) {
    for (const tab of tabs) {
        const selected = tab === selectedTab;
        tab.setAttribute('aria-selected', String(selected));
        tab.tabIndex = selected ? 0 : -1;
        document.getElementById(tab.getAttribute('aria-controls')).hidden = !selected;
    }
    if (selectedTab === pipelineTab && currentResult) renderStage();
    selectedTab.focus();
}

for (const tab of tabs) {
    tab.addEventListener('click', () => showView(tab));
    tab.addEventListener('keydown', event => {
        const index = tabs.indexOf(tab);
        const destination = {
            ArrowLeft: tabs[(index - 1 + tabs.length) % tabs.length],
            ArrowRight: tabs[(index + 1) % tabs.length],
            Home: tabs[0],
            End: tabs[tabs.length - 1],
        }[event.key];
        if (destination) {
            event.preventDefault();
            showView(destination);
        }
    });
}
document.querySelector('#inspect-pipeline').addEventListener('click', () => showView(pipelineTab));
document.querySelector('#back-to-measure').addEventListener('click', () => showView(measureTab));

const stageButtons = stages.map((stage, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = `${index + 1}. ${stage.title}`;
    button.addEventListener('click', () => selectStage(index));
    stageNav.append(button);
    stagePicker.add(new Option(button.textContent, index));
    return button;
});

function selectStage(index) {
    if (!currentResult || index < 0 || index >= stages.length) return;
    stageIndex = index;
    renderStage();
}

stagePicker.addEventListener('change', () => selectStage(stagePicker.selectedIndex));
previous.addEventListener('click', () => selectStage(stageIndex - 1));
next.addEventListener('click', () => selectStage(stageIndex + 1));
compareToggle.addEventListener('change', renderComparison);

function renderComparison() {
    const visible = !compareOption.hidden && compareToggle.checked;
    comparison.hidden = !visible;
    stageCaption.hidden = !visible;
    stageImages.classList.toggle('comparing', visible);
    if (visible) comparisonImage.src = currentResult.pipeline.previews.original;
    else comparisonImage.removeAttribute('src');
}

function renderStage() {
    const stage = stages[stageIndex];
    stageTitle.textContent = stage.title;
    stagePicker.selectedIndex = stageIndex;
    stageCaption.textContent = stage.title;
    stageDescription.textContent = stage.description;
    stageImage.alt = `${stage.title} stage for the current measurement`;
    const isMeasurement = stage.key === 'measurement';
    stageImage.src = isMeasurement ? currentResult.annotated_image : currentResult.pipeline.previews[stage.key];
    previous.disabled = stageIndex === 0;
    next.disabled = stageIndex === stages.length - 1;
    stageButtons.forEach((button, index) => {
        if (index === stageIndex) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
    });

    stageMetadata.replaceChildren();
    for (const [label, value] of stage.parameters(currentResult)) {
        const term = document.createElement('dt');
        const detail = document.createElement('dd');
        term.textContent = label;
        detail.textContent = value;
        stageMetadata.append(term, detail);
    }

    compareOption.hidden = !isMeasurement && stage.key !== 'perspective_correction';
    if (compareOption.hidden) compareToggle.checked = false;
    renderComparison();

    example.hidden = !isMeasurement;
    if (isMeasurement) renderWorkedExample();
}

function renderWorkedExample() {
    const first = currentResult.objects[0];
    workedValues.hidden = !first;
    workedObject.textContent = first ? `Object ${first.id}` : 'A measured object is needed for a worked conversion.';
    if (!first) return;
    const scale = currentResult.pixels_per_mm;
    workedLength.textContent = `${first.length_px.toFixed(2)} px ÷ ${scale} px/mm ≈ ${first.length_mm.toFixed(1)} mm`;
    workedWidth.textContent = `${first.width_px.toFixed(2)} px ÷ ${scale} px/mm ≈ ${first.width_mm.toFixed(1)} mm`;
}

export function setPipelineResult(result, { isSample = false, errorMessage = '' } = {}) {
    currentResult = result;
    stageIndex = 0;
    emptyView.hidden = Boolean(result);
    content.hidden = !result;
    pipelineSource.hidden = !result;
    pipelineSource.textContent = isSample ? 'Coaster example' : 'Uploaded photograph';
    pipelineStatus.textContent = errorMessage || 'Measure a photograph or try the coaster example to see its eight stages.';
    compareToggle.checked = false;
    comparison.hidden = true;
    comparisonImage.removeAttribute('src');
    stageImage.removeAttribute('src');
    if (result && !pipelineView.hidden) renderStage();
}
