import {
	DrawingUtils,
	FaceLandmarker,
	FilesetResolver,
	HandLandmarker,
	ObjectDetector,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest";

const MODE_CONFIG = {
	hybrid: {
		label: "Hybrid mode",
		pipeline: "Hybrid object + landmarks",
		focus: "Objects, hands, and face mesh",
		objects: true,
		hands: true,
		face: true,
	},
	objects: {
		label: "Object mode",
		pipeline: "Object detector only",
		focus: "Bounding boxes and semantic labels",
		objects: true,
		hands: false,
		face: false,
	},
	hands: {
		label: "Hands mode",
		pipeline: "Hand landmarks",
		focus: "Gesture structure and hand skeleton",
		objects: false,
		hands: true,
		face: false,
	},
	face: {
		label: "Face mesh mode",
		pipeline: "Face contour mesh",
		focus: "Facial contours and cinematic halo",
		objects: false,
		hands: false,
		face: true,
	},
};

const elements = {
	body: document.body,
	video: document.querySelector("#video"),
	overlay: document.querySelector("#overlay"),
	stageViewport: document.querySelector("#stageViewport"),
	stagePlaceholder: document.querySelector("#stagePlaceholder"),
	modelStatus: document.querySelector("#modelStatus"),
	cameraBadge: document.querySelector("#cameraBadge"),
	modeLabel: document.querySelector("#modeLabel"),
	objectsStat: document.querySelector("#objectsStat"),
	handsStat: document.querySelector("#handsStat"),
	facesStat: document.querySelector("#facesStat"),
	topObjectStat: document.querySelector("#topObjectStat"),
	fpsBadge: document.querySelector("#fpsBadge"),
	focusBadge: document.querySelector("#focusBadge"),
	pipelineCopy: document.querySelector("#pipelineCopy"),
	latencyCopy: document.querySelector("#latencyCopy"),
	deployCopy: document.querySelector("#deployCopy"),
	cameraSelect: document.querySelector("#cameraSelect"),
	confidenceSlider: document.querySelector("#confidenceSlider"),
	confidenceValue: document.querySelector("#confidenceValue"),
	mirrorToggle: document.querySelector("#mirrorToggle"),
	modelHealth: document.querySelector("#modelHealth"),
	cameraHealth: document.querySelector("#cameraHealth"),
	modeHealth: document.querySelector("#modeHealth"),
	rendererHealth: document.querySelector("#rendererHealth"),
	eventLog: document.querySelector("#eventLog"),
	modeButtons: [...document.querySelectorAll("[data-mode]")],
	styleButtons: [...document.querySelectorAll("[data-style]")],
	commandButtons: [...document.querySelectorAll("[data-command]")],
};

const state = {
	mode: "hybrid",
	style: elements.body.dataset.style || "aurora",
	confidence: Number(elements.confidenceSlider.value) / 100,
	running: false,
	mirror: elements.mirrorToggle.checked,
	stream: null,
	currentDeviceId: "",
	devices: [],
	lastVideoTime: -1,
	lastFrameTimestamp: 0,
	fps: 0,
	detectorsReady: false,
	detectorsPromise: null,
	rendererProfile: "Waiting",
	logs: [],
	ctx: elements.overlay.getContext("2d", { alpha: true }),
	drawingUtils: null,
	detectors: {
		object: null,
		hand: null,
		face: null,
	},
};

const MODEL_PATHS = {
	object: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite",
	hand: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
	face: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
};

bootstrap();

function bootstrap() {
	elements.video.playsInline = true;
	elements.confidenceValue.textContent = `${Math.round(state.confidence * 100)}%`;
	applyMode("hybrid", false);
	applyStyle(state.style, false);
	applyMirror(state.mirror);

	pushLog("Workspace initialized.");
	pushLog("The detector is designed for browser-side inference.");
	pushLog("Start camera to warm up live tracking.");

	elements.commandButtons.forEach((button) => {
		button.addEventListener("click", () => handleCommand(button.dataset.command));
	});

	elements.modeButtons.forEach((button) => {
		button.addEventListener("click", () => applyMode(button.dataset.mode));
	});

	elements.styleButtons.forEach((button) => {
		button.addEventListener("click", () => applyStyle(button.dataset.style));
	});

	elements.confidenceSlider.addEventListener("input", () => {
		state.confidence = Number(elements.confidenceSlider.value) / 100;
		elements.confidenceValue.textContent = `${Math.round(state.confidence * 100)}%`;
		pushLog(`Object threshold updated to ${Math.round(state.confidence * 100)}%.`);
	});

	elements.cameraSelect.addEventListener("change", async () => {
		const nextDevice = elements.cameraSelect.value;
		if (!state.running) {
			state.currentDeviceId = nextDevice;
			return;
		}
		await startCamera(nextDevice);
	});

	elements.mirrorToggle.addEventListener("change", () => {
		applyMirror(elements.mirrorToggle.checked);
	});

	if (navigator.mediaDevices?.addEventListener) {
		navigator.mediaDevices.addEventListener("devicechange", refreshCameraDevices);
	}

	window.addEventListener("resize", resizeOverlay);
	ensureVisionReady().catch((error) => {
		console.error(error);
		setModelStatus("Gagal memuat runtime vision");
		pushLog("Failed to load MediaPipe runtime.");
	});
}

function handleCommand(command) {
	switch (command) {
		case "start-camera":
			startCamera(elements.cameraSelect.value || state.currentDeviceId).catch((error) => {
				console.error(error);
			});
			break;
		case "stop-camera":
			stopCamera();
			break;
		case "capture-frame":
			captureFrame();
			break;
		case "scan-all":
			applyMode("hybrid");
			break;
		case "scan-objects":
			applyMode("objects");
			break;
		case "scan-hands":
			applyMode("hands");
			break;
		case "scan-face":
			applyMode("face");
			break;
		default:
			break;
	}
}

function applyMode(mode, emitLog = true) {
	if (!MODE_CONFIG[mode]) {
		return;
	}

	state.mode = mode;
	const config = MODE_CONFIG[mode];
	elements.modeLabel.textContent = config.label;
	elements.pipelineCopy.textContent = config.pipeline;
	elements.modeHealth.textContent = config.label;
	elements.focusBadge.textContent = config.focus;

	elements.modeButtons.forEach((button) => {
		const isActive = button.dataset.mode === mode;
		button.classList.toggle("is-active", isActive);
		button.setAttribute("aria-pressed", String(isActive));
	});

	if (emitLog) {
		pushLog(`Observation preset changed to ${config.label}.`);
	}
}

function applyStyle(style, emitLog = true) {
	state.style = style;
	elements.body.dataset.style = style;

	elements.styleButtons.forEach((button) => {
		const isActive = button.dataset.style === style;
		button.classList.toggle("is-active", isActive);
		button.setAttribute("aria-pressed", String(isActive));
	});

	if (emitLog) {
		pushLog(`Visual palette switched to ${capitalize(style)}.`);
	}
}

function applyMirror(enabled) {
	state.mirror = enabled;
	elements.stageViewport.classList.toggle("is-mirrored", enabled);
	elements.rendererHealth.textContent = enabled ? `${state.rendererProfile} / mirrored` : state.rendererProfile;
	pushLog(`Mirror preview ${enabled ? "enabled" : "disabled"}.`);
}

async function ensureVisionReady() {
	if (state.detectorsReady) {
		return state.detectors;
	}

	if (state.detectorsPromise) {
		return state.detectorsPromise;
	}

	setModelStatus("Memuat MediaPipe tasks...");
	state.detectorsPromise = loadDetectors();
	return state.detectorsPromise;
}

async function loadDetectors() {
	try {
		const vision = await FilesetResolver.forVisionTasks(
			"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm",
		);

		const [objectRuntime, handRuntime, faceRuntime] = await Promise.all([
			createDetectorWithFallback(
				"Object detector",
				(options) => ObjectDetector.createFromOptions(vision, options),
				{
					baseOptions: { modelAssetPath: MODEL_PATHS.object },
					runningMode: "VIDEO",
					maxResults: 8,
					scoreThreshold: 0.2,
				},
			),
			createDetectorWithFallback(
				"Hand landmarker",
				(options) => HandLandmarker.createFromOptions(vision, options),
				{
					baseOptions: { modelAssetPath: MODEL_PATHS.hand },
					runningMode: "VIDEO",
					numHands: 2,
				},
			),
			createDetectorWithFallback(
				"Face landmarker",
				(options) => FaceLandmarker.createFromOptions(vision, options),
				{
					baseOptions: { modelAssetPath: MODEL_PATHS.face },
					runningMode: "VIDEO",
					numFaces: 1,
					outputFaceBlendshapes: false,
					outputFacialTransformationMatrixes: false,
				},
			),
		]);

		state.detectors.object = objectRuntime.instance;
		state.detectors.hand = handRuntime.instance;
		state.detectors.face = faceRuntime.instance;
		state.rendererProfile = [objectRuntime.delegate, handRuntime.delegate, faceRuntime.delegate].includes("CPU")
			? "CPU fallback"
			: "GPU preferred";
		state.drawingUtils = new DrawingUtils(state.ctx);
		state.detectorsReady = true;

		setModelStatus("Runtime vision siap");
		elements.modelHealth.textContent = "Online";
		elements.rendererHealth.textContent = state.mirror
			? `${state.rendererProfile} / mirrored`
			: state.rendererProfile;
		pushLog("MediaPipe runtime loaded.");
		return state.detectors;
	} catch (error) {
		state.detectorsPromise = null;
		elements.modelHealth.textContent = "Failed";
		throw error;
	}
}

async function createDetectorWithFallback(label, factory, options) {
	try {
		const instance = await factory({
			...options,
			baseOptions: {
				...options.baseOptions,
				delegate: "GPU",
			},
		});
		return { instance, delegate: "GPU" };
	} catch (error) {
		console.warn(`${label} GPU path failed, falling back to CPU.`, error);
		pushLog(`${label} switched to CPU fallback.`);
		const instance = await factory({
			...options,
			baseOptions: {
				...options.baseOptions,
				delegate: "CPU",
			},
		});
		return { instance, delegate: "CPU" };
	}
}

async function startCamera(deviceId = "") {
	if (!navigator.mediaDevices?.getUserMedia) {
		pushLog("This browser does not support camera access.");
		elements.cameraHealth.textContent = "Unsupported";
		return;
	}

	await ensureVisionReady();
	stopCamera(false);

	const constraints = {
		audio: false,
		video: deviceId
			? {
				  deviceId: { exact: deviceId },
				  width: { ideal: 1280 },
				  height: { ideal: 720 },
			  }
			: {
				  facingMode: "user",
				  width: { ideal: 1280 },
				  height: { ideal: 720 },
			  },
	};

	try {
		const stream = await navigator.mediaDevices.getUserMedia(constraints);
		state.stream = stream;
		state.running = true;
		state.lastVideoTime = -1;
		elements.video.srcObject = stream;
		await elements.video.play();

		const track = stream.getVideoTracks()[0];
		state.currentDeviceId = track?.getSettings().deviceId || deviceId || "";
		elements.stageViewport.classList.add("is-streaming");
		elements.cameraBadge.textContent = "Camera live";
		elements.cameraHealth.textContent = "Live";
		elements.deployCopy.textContent = "Streaming on static hosting";
		pushLog("Camera stream connected.");

		await refreshCameraDevices();
		resizeOverlay();
		requestAnimationFrame(processFrame);
	} catch (error) {
		state.running = false;
		elements.stageViewport.classList.remove("is-streaming");
		elements.cameraBadge.textContent = "Permission needed";
		elements.cameraHealth.textContent = "Blocked";
		pushLog("Camera permission was denied or unavailable.");
		throw error;
	}
}

function stopCamera(logIt = true) {
	if (state.stream) {
		state.stream.getTracks().forEach((track) => track.stop());
	}
	state.stream = null;
	state.running = false;
	state.lastVideoTime = -1;
	elements.video.srcObject = null;
	elements.stageViewport.classList.remove("is-streaming");
	elements.cameraBadge.textContent = "Camera offline";
	elements.cameraHealth.textContent = "Offline";
	elements.fpsBadge.textContent = "0 FPS";
	elements.latencyCopy.textContent = "Waiting for live frames";
	clearCanvas();

	if (logIt) {
		pushLog("Camera stream stopped.");
	}
}

async function refreshCameraDevices() {
	if (!navigator.mediaDevices?.enumerateDevices) {
		return;
	}

	const devices = await navigator.mediaDevices.enumerateDevices();
	state.devices = devices.filter((device) => device.kind === "videoinput");

	const previousValue = elements.cameraSelect.value;
	elements.cameraSelect.innerHTML = "";

	if (!state.devices.length) {
		const option = document.createElement("option");
		option.value = "";
		option.textContent = "Default camera";
		elements.cameraSelect.append(option);
		return;
	}

	state.devices.forEach((device, index) => {
		const option = document.createElement("option");
		option.value = device.deviceId;
		option.textContent = device.label || `Camera ${index + 1}`;
		elements.cameraSelect.append(option);
	});

	const nextValue = state.devices.some((device) => device.deviceId === state.currentDeviceId)
		? state.currentDeviceId
		: previousValue;
	elements.cameraSelect.value = nextValue || state.devices[0].deviceId;
}

function resizeOverlay() {
	const width = elements.stageViewport.clientWidth;
	const height = elements.stageViewport.clientHeight;
	const dpr = window.devicePixelRatio || 1;

	elements.overlay.width = Math.max(1, Math.floor(width * dpr));
	elements.overlay.height = Math.max(1, Math.floor(height * dpr));
	state.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
	state.ctx.lineJoin = "round";
	state.ctx.lineCap = "round";
}

function processFrame(timestamp) {
	if (!state.running || elements.video.readyState < 2) {
		return;
	}

	if (elements.video.currentTime === state.lastVideoTime) {
		requestAnimationFrame(processFrame);
		return;
	}

	state.lastVideoTime = elements.video.currentTime;
	resizeOverlay();

	const config = MODE_CONFIG[state.mode];
	const results = {
		objects: config.objects ? state.detectors.object.detectForVideo(elements.video, timestamp) : null,
		hands: config.hands ? state.detectors.hand.detectForVideo(elements.video, timestamp) : null,
		face: config.face ? state.detectors.face.detectForVideo(elements.video, timestamp) : null,
	};

	const summary = summarizeResults(results);
	drawScene(results, summary);
	updateStats(summary, timestamp);

	requestAnimationFrame(processFrame);
}

function summarizeResults(results) {
	const objectDetections = (results.objects?.detections || [])
		.map((detection) => {
			const category = detection.categories?.[0];
			return {
				label: category?.categoryName || "Unknown",
				score: category?.score || 0,
				box: detection.boundingBox,
			};
		})
		.filter((detection) => detection.score >= state.confidence)
		.sort((left, right) => right.score - left.score);

	const handCount = results.hands?.landmarks?.length || 0;
	const faceCount = results.face?.faceLandmarks?.length || 0;
	const topObject = objectDetections[0]
		? `${objectDetections[0].label} ${Math.round(objectDetections[0].score * 100)}%`
		: "Belum ada";

	return {
		objects: objectDetections,
		handCount,
		faceCount,
		topObject,
	};
}

function drawScene(results, summary) {
	clearCanvas();
	drawHudGrid();
	summary.objects.forEach((detection) => drawDetectionBox(detection));
	drawHands(results.hands);
	drawFace(results.face);
	drawHalos(results, summary);
}

function drawHudGrid() {
	const width = elements.stageViewport.clientWidth;
	const height = elements.stageViewport.clientHeight;

	state.ctx.save();
	state.ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
	state.ctx.lineWidth = 1;
	for (let x = 0; x <= width; x += 140) {
		state.ctx.beginPath();
		state.ctx.moveTo(x, 0);
		state.ctx.lineTo(x, height);
		state.ctx.stroke();
	}
	for (let y = 0; y <= height; y += 120) {
		state.ctx.beginPath();
		state.ctx.moveTo(0, y);
		state.ctx.lineTo(width, y);
		state.ctx.stroke();
	}
	state.ctx.restore();
}

function drawDetectionBox(detection) {
	if (!detection.box) {
		return;
	}

	const box = mapBoundingBox(detection.box);
	state.ctx.save();
	state.ctx.shadowColor = "rgba(89, 242, 255, 0.42)";
	state.ctx.shadowBlur = 18;
	state.ctx.strokeStyle = "rgba(89, 242, 255, 0.92)";
	state.ctx.lineWidth = 2.2;
	roundRect(state.ctx, box.x, box.y, box.width, box.height, 18);
	state.ctx.stroke();
	state.ctx.restore();

	const label = `${detection.label} ${Math.round(detection.score * 100)}%`;
	drawLabel(label, box.x + 10, Math.max(16, box.y - 12), "rgba(89, 242, 255, 0.18)");
}

function drawHands(handResults) {
	if (!handResults?.landmarks?.length) {
		return;
	}

	handResults.landmarks.forEach((landmarks, index) => {
		const mapped = landmarks.map(mapNormalizedLandmark);
		const handedness = handResults.handedness?.[index]?.[0]?.displayName || "Hand";

		state.drawingUtils.drawConnectors(mapped, HandLandmarker.HAND_CONNECTIONS, {
			color: "rgba(255, 79, 216, 0.72)",
			lineWidth: 3,
		});

		mapped.forEach((point) => {
			state.ctx.save();
			state.ctx.fillStyle = "rgba(255, 79, 216, 0.95)";
			state.ctx.shadowColor = "rgba(255, 79, 216, 0.52)";
			state.ctx.shadowBlur = 14;
			state.ctx.beginPath();
			state.ctx.arc(point.x, point.y, 3.4, 0, Math.PI * 2);
			state.ctx.fill();
			state.ctx.restore();
		});

		const anchor = mapped[9];
		if (anchor) {
			drawLabel(handedness, anchor.x + 18, anchor.y - 16, "rgba(255, 79, 216, 0.18)");
		}
	});
}

function drawFace(faceResults) {
	if (!faceResults?.faceLandmarks?.length) {
		return;
	}

	faceResults.faceLandmarks.forEach((landmarks) => {
		const mapped = landmarks.map(mapNormalizedLandmark);
		state.drawingUtils.drawConnectors(mapped, FaceLandmarker.FACE_LANDMARKS_TESSELATION, {
			color: "rgba(116, 255, 188, 0.16)",
			lineWidth: 1,
		});
		state.drawingUtils.drawConnectors(mapped, FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, {
			color: "rgba(116, 255, 188, 0.68)",
			lineWidth: 2,
		});
		state.drawingUtils.drawConnectors(mapped, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, {
			color: "rgba(89, 242, 255, 0.62)",
			lineWidth: 1.5,
		});
		state.drawingUtils.drawConnectors(mapped, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, {
			color: "rgba(89, 242, 255, 0.62)",
			lineWidth: 1.5,
		});
		state.drawingUtils.drawConnectors(mapped, FaceLandmarker.FACE_LANDMARKS_LIPS, {
			color: "rgba(255, 122, 109, 0.58)",
			lineWidth: 1.5,
		});
	});
}

function drawHalos(results, summary) {
	if (summary.objects[0]?.box) {
		const box = mapBoundingBox(summary.objects[0].box);
		drawEllipse(box.x + box.width / 2, box.y + box.height / 2, box.width * 0.7, box.height * 0.88, "rgba(102, 166, 255, 0.3)");
	}

	const handLandmarks = results.hands?.landmarks || [];
	handLandmarks.forEach((landmarks) => {
		const mapped = landmarks.map(mapNormalizedLandmark);
		const center = mapped[9];
		if (center) {
			drawEllipse(center.x, center.y, 74, 58, "rgba(255, 79, 216, 0.18)");
		}
	});

	const faceLandmarks = results.face?.faceLandmarks?.[0];
	if (faceLandmarks?.length) {
		const mapped = faceLandmarks.map(mapNormalizedLandmark);
		const bounds = getBounds(mapped);
		drawEllipse(
			bounds.centerX,
			bounds.centerY,
			bounds.width * 0.72,
			bounds.height * 0.98,
			"rgba(63, 243, 199, 0.14)",
		);
	}
}

function updateStats(summary, timestamp) {
	const delta = timestamp - state.lastFrameTimestamp;
	if (delta > 0) {
		state.fps = 1000 / delta;
	}
	state.lastFrameTimestamp = timestamp;

	elements.objectsStat.textContent = String(summary.objects.length);
	elements.handsStat.textContent = String(summary.handCount);
	elements.facesStat.textContent = String(summary.faceCount);
	elements.topObjectStat.textContent = summary.topObject;
	elements.fpsBadge.textContent = `${Math.round(state.fps)} FPS`;
	elements.latencyCopy.textContent = `${Math.round(1000 / Math.max(state.fps, 1))} ms visual cadence`;
}

function captureFrame() {
	if (!state.running) {
		pushLog("Start the camera before capturing a frame.");
		return;
	}

	const width = elements.stageViewport.clientWidth;
	const height = elements.stageViewport.clientHeight;
	const exportCanvas = document.createElement("canvas");
	const exportCtx = exportCanvas.getContext("2d");
	const metrics = getRenderMetrics();

	exportCanvas.width = width;
	exportCanvas.height = height;

	if (state.mirror) {
		exportCtx.translate(width, 0);
		exportCtx.scale(-1, 1);
	}

	exportCtx.drawImage(
		elements.video,
		metrics.offsetX,
		metrics.offsetY,
		metrics.drawWidth,
		metrics.drawHeight,
	);
	exportCtx.drawImage(
		elements.overlay,
		0,
		0,
		elements.overlay.width,
		elements.overlay.height,
		0,
		0,
		width,
		height,
	);

	const link = document.createElement("a");
	link.href = exportCanvas.toDataURL("image/png");
	link.download = `neon-canvas-vision-${Date.now()}.png`;
	link.click();

	pushLog("Frame capture exported as PNG.");
}

function setModelStatus(message) {
	elements.modelStatus.textContent = message;
}

function pushLog(message) {
	const entry = {
		message,
		time: new Date().toLocaleTimeString("id-ID", {
			hour: "2-digit",
			minute: "2-digit",
			second: "2-digit",
		}),
	};

	state.logs = [entry, ...state.logs].slice(0, 6);
	renderLogs();
}

function renderLogs() {
	elements.eventLog.innerHTML = "";
	state.logs.forEach((entry) => {
		const item = document.createElement("li");
		item.innerHTML = `<time>${entry.time}</time><span>${entry.message}</span>`;
		elements.eventLog.append(item);
	});
}

function clearCanvas() {
	state.ctx.clearRect(0, 0, elements.stageViewport.clientWidth, elements.stageViewport.clientHeight);
}

function mapBoundingBox(box) {
	const metrics = getRenderMetrics();
	return {
		x: metrics.offsetX + box.originX * metrics.scale,
		y: metrics.offsetY + box.originY * metrics.scale,
		width: box.width * metrics.scale,
		height: box.height * metrics.scale,
	};
}

function mapNormalizedLandmark(landmark) {
	const metrics = getRenderMetrics();
	return {
		x: metrics.offsetX + landmark.x * metrics.videoWidth * metrics.scale,
		y: metrics.offsetY + landmark.y * metrics.videoHeight * metrics.scale,
		z: landmark.z,
	};
}

function getRenderMetrics() {
	const width = elements.stageViewport.clientWidth;
	const height = elements.stageViewport.clientHeight;
	const videoWidth = elements.video.videoWidth || width || 1;
	const videoHeight = elements.video.videoHeight || height || 1;
	const scale = Math.max(width / videoWidth, height / videoHeight);
	const drawWidth = videoWidth * scale;
	const drawHeight = videoHeight * scale;

	return {
		width,
		height,
		videoWidth,
		videoHeight,
		scale,
		drawWidth,
		drawHeight,
		offsetX: (width - drawWidth) / 2,
		offsetY: (height - drawHeight) / 2,
	};
}

function drawLabel(text, x, y, fill) {
	state.ctx.save();
	state.ctx.font = '500 12px "IBM Plex Mono"';
	const paddingX = 12;
	const paddingY = 8;
	const textWidth = state.ctx.measureText(text).width;
	const width = textWidth + paddingX * 2;
	const height = 32;

	roundRect(state.ctx, x, y, width, height, 12);
	state.ctx.fillStyle = fill;
	state.ctx.fill();
	state.ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
	state.ctx.stroke();
	state.ctx.fillStyle = "rgba(255, 255, 255, 0.95)";
	state.ctx.fillText(text, x + paddingX, y + height / 2 + 4);
	state.ctx.restore();
}

function drawEllipse(x, y, radiusX, radiusY, strokeStyle) {
	state.ctx.save();
	state.ctx.strokeStyle = strokeStyle;
	state.ctx.lineWidth = 2;
	state.ctx.shadowColor = strokeStyle;
	state.ctx.shadowBlur = 18;
	state.ctx.beginPath();
	state.ctx.ellipse(x, y, radiusX, radiusY, 0, 0, Math.PI * 2);
	state.ctx.stroke();
	state.ctx.restore();
}

function getBounds(points) {
	let minX = Number.POSITIVE_INFINITY;
	let minY = Number.POSITIVE_INFINITY;
	let maxX = Number.NEGATIVE_INFINITY;
	let maxY = Number.NEGATIVE_INFINITY;

	points.forEach((point) => {
		minX = Math.min(minX, point.x);
		minY = Math.min(minY, point.y);
		maxX = Math.max(maxX, point.x);
		maxY = Math.max(maxY, point.y);
	});

	return {
		centerX: (minX + maxX) / 2,
		centerY: (minY + maxY) / 2,
		width: maxX - minX,
		height: maxY - minY,
	};
}

function roundRect(ctx, x, y, width, height, radius) {
	ctx.beginPath();
	ctx.moveTo(x + radius, y);
	ctx.lineTo(x + width - radius, y);
	ctx.quadraticCurveTo(x + width, y, x + width, y + radius);
	ctx.lineTo(x + width, y + height - radius);
	ctx.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
	ctx.lineTo(x + radius, y + height);
	ctx.quadraticCurveTo(x, y + height, x, y + height - radius);
	ctx.lineTo(x, y + radius);
	ctx.quadraticCurveTo(x, y, x + radius, y);
	ctx.closePath();
}

function capitalize(value) {
	return `${value.charAt(0).toUpperCase()}${value.slice(1)}`;
}