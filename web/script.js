// Configuration Constants
const API_BASE_URL = 'http://127.0.0.1:8000';

// Global Chart Instances
let churnDoughnutChart = null;
let spendBarChart = null;
let inactivityLineChart = null;

// Selected File Reference
let selectedFile = null;

// DOM Elements
const dropZone = document.getElementById('drop-zone');
const dropZoneDefault = document.getElementById('drop-zone-default');
const dropZoneSelected = document.getElementById('drop-zone-selected');
const fileInput = document.getElementById('file-input');
const btnPredict = document.getElementById('btn-predict');
const btnRemoveFile = document.getElementById('btn-remove-file');
const selectedFileName = document.getElementById('selected-file-name');
const selectedFileSize = document.getElementById('selected-file-size');

const emptyState = document.getElementById('empty-state');
const loadingState = document.getElementById('loading-state');
const resultsDisplay = document.getElementById('results-display');
const btnDownloadResults = document.getElementById('btn-download-results');

document.addEventListener('DOMContentLoaded', () => {
    // 1. Initial State Setup
    resetUI();

    // 2. Drag and Drop Event Listeners
    dropZone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    ['dragleave', 'dragend'].forEach(type => {
        dropZone.addEventListener(type, () => {
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    // Remove file button handler
    btnRemoveFile.addEventListener('click', (e) => {
        e.stopPropagation(); // Avoid triggering dropZone click event
        resetUI();
    });

    // Run prediction button handler
    btnPredict.addEventListener('click', runPrediction);
});

// File Selection Handler
function handleFileSelection(file) {
    if (file.type !== 'text/csv' && !file.name.endsWith('.csv')) {
        alert('Please select a valid CSV transaction file.');
        return;
    }
    
    selectedFile = file;
    
    // Update labels and classes
    selectedFileName.textContent = file.name;
    selectedFileSize.textContent = `${(file.size / 1024).toFixed(1)} KB · Click to replace`;
    
    // Toggle view states inside dropzone
    dropZoneDefault.style.display = 'none';
    dropZoneSelected.style.display = 'flex';
    dropZone.classList.add('active-file');
    
    // Enable run prediction button
    btnPredict.disabled = false;
}

// Reset UI state to empty upload zone
function resetUI() {
    selectedFile = null;
    fileInput.value = '';
    
    // Reset drop zone views
    dropZoneDefault.style.display = 'flex';
    dropZoneSelected.style.display = 'none';
    dropZone.classList.remove('active-file');
    
    // Disable run prediction button
    btnPredict.disabled = true;
    
    // Reset main content panels
    emptyState.style.display = 'flex';
    loadingState.style.display = 'none';
    resultsDisplay.style.display = 'none';
}

// Trigger prediction and API fetch
async function runPrediction() {
    if (!selectedFile) return;

    // Show loading spinner, hide empty state and previous results
    emptyState.style.display = 'none';
    resultsDisplay.style.display = 'none';
    loadingState.style.display = 'flex';
    btnPredict.disabled = true;
    btnRemoveFile.disabled = true;

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const response = await fetch(`${API_BASE_URL}/predict/batch`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error("Backend failed to process transactional CSV file");
        const data = await response.json();
        
        // Hide loading state and show results layout
        loadingState.style.display = 'none';
        resultsDisplay.style.display = 'flex';
        btnPredict.disabled = false;
        btnRemoveFile.disabled = false;

        // Render metrics cards and charts
        displayOutputMetrics(data.metrics);
        setupDownloadLink(data.csv_data);

    } catch (error) {
        console.error('Batch process run failed:', error);
        alert('Failed to process batch CSV. Please check that the local API server is running and the CSV columns are correct.');
        loadingState.style.display = 'none';
        emptyState.style.display = 'flex';
        btnPredict.disabled = false;
        btnRemoveFile.disabled = false;
    }
}

// Display metrics in text fields and graphs
function displayOutputMetrics(metrics) {
    // 1. Update text metrics in Row 1 cards
    document.getElementById('res-total-customers').textContent = metrics.total_records.toLocaleString();
    document.getElementById('res-avg-churn').textContent = `${metrics.avg_churn_rate}%`;
    document.getElementById('res-avg-churn-sub').textContent = `${metrics.churned_count.toLocaleString()} at risk`;
    document.getElementById('res-avg-ltv').textContent = `$${metrics.avg_ltv.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;
    document.getElementById('res-top-spend').textContent = `$${metrics.top_customer_spend.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;

    // 2. Update Doughnut card details
    document.getElementById('res-retained-count').textContent = metrics.retained_count.toLocaleString();
    document.getElementById('res-churned-count').textContent = metrics.churned_count.toLocaleString();

    // 3. Update Cohort detail values at the bottom of the line chart
    document.getElementById('cohort-active-val').textContent = `${metrics.cohort_churn_rates.values[0]}%`;
    document.getElementById('cohort-warm-val').textContent = `${metrics.cohort_churn_rates.values[1]}%`;
    document.getElementById('cohort-cold-val').textContent = `${metrics.cohort_churn_rates.values[2]}%`;
    document.getElementById('cohort-inactive-val').textContent = `${metrics.cohort_churn_rates.values[3]}%`;

    // 4. Render Graphs
    renderDashboardCharts(metrics);
}

// Render the 3 graphs using ChartJS with clean light-theme stylings
function renderDashboardCharts(metrics) {
    // Shared Axis Styling
    const axisOptions = {
        grid: { color: '#f1f5f9' },
        ticks: { color: '#64748b', font: { family: 'Inter', size: 11 } }
    };

    // 1. Churn vs Retention Doughnut Chart
    const ctxChurn = document.getElementById('churnDoughnutChart').getContext('2d');
    if (churnDoughnutChart) churnDoughnutChart.destroy();
    churnDoughnutChart = new Chart(ctxChurn, {
        type: 'doughnut',
        data: {
            labels: ['Retained', 'Churned'],
            datasets: [{
                data: [metrics.retained_count, metrics.churned_count],
                backgroundColor: ['#10b981', '#ef4444'],
                borderWidth: 2,
                borderColor: '#ffffff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '65%',
            plugins: {
                legend: { display: false } // We use HTML legend to match Figma
            }
        }
    });

    // 2. Spend Distribution Bar Chart
    const ctxSpend = document.getElementById('spendBarChart').getContext('2d');
    if (spendBarChart) spendBarChart.destroy();
    spendBarChart = new Chart(ctxSpend, {
        type: 'bar',
        data: {
            labels: metrics.spend_distribution.labels,
            datasets: [{
                label: 'Customer Records Count',
                data: metrics.spend_distribution.values,
                backgroundColor: '#2563eb',
                borderRadius: 4,
                barThickness: 32
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: axisOptions,
                y: axisOptions
            }
        }
    });

    // 3. Churn Risk by Inactivity Line Chart
    const ctxInactivity = document.getElementById('inactivityLineChart').getContext('2d');
    if (inactivityLineChart) inactivityLineChart.destroy();
    inactivityLineChart = new Chart(ctxInactivity, {
        type: 'line',
        data: {
            labels: metrics.cohort_churn_rates.labels,
            datasets: [{
                label: 'Churn Risk Probability (%)',
                data: metrics.cohort_churn_rates.values,
                borderColor: '#2563eb',
                backgroundColor: 'rgba(37, 99, 235, 0.05)',
                borderWidth: 2,
                pointBackgroundColor: '#2563eb',
                pointBorderColor: '#ffffff',
                pointBorderWidth: 2,
                pointRadius: 5,
                fill: true,
                tension: 0.15
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const labelMap = {
                                "Active": "Active / < 30 days",
                                "Warm": "Warm / 30-90 days",
                                "Cold": "Cold / 90-180 days",
                                "Inactive": "Inactive / 180+ days"
                            };
                            const fullLabel = labelMap[context.label] || context.label;
                            return `${fullLabel} : ${context.raw}%`;
                        }
                    }
                }
            },
            scales: {
                x: axisOptions,
                y: {
                    ...axisOptions,
                    min: 0,
                    max: 100,
                    ticks: {
                        ...axisOptions.ticks,
                        callback: value => `${value}%`
                    }
                }
            }
        }
    });
}

// Download Predicted Results CSV Link binding
function setupDownloadLink(csvString) {
    // Remove old listeners to avoid multiple download triggers
    const oldBtn = btnDownloadResults;
    const newBtn = oldBtn.cloneNode(true);
    oldBtn.parentNode.replaceChild(newBtn, oldBtn);

    newBtn.addEventListener('click', () => {
        const blob = new Blob([csvString], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.setAttribute('href', url);
        link.setAttribute('download', 'predicted_customer_scores.csv');
        link.style.visibility = 'hidden';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
    });
}
