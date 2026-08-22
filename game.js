// ============================================================================
// DriftMaster: 3D 4WD Rallycross Simulation & 6-DOF IMU Telemetry (Three.js)
// ============================================================================

(function() {
  'use strict';

  // --- Surface Definitions ---
  const SURFACES = [
    { name: 'Asphalt (Dry Tarmac)', mu: 1.05, minZ: -250, maxZ: -100, color: 0x24272c, rough: 0.85, metal: 0.05, label: 'ASPHALT (DRY)', badgeClass: 'asphalt', icon: '🏁' },
    { name: 'Gravel (Loose Dirt)',  mu: 0.60, minZ: -100, maxZ:   60, color: 0x7c5a3a, rough: 0.98, metal: 0.02, label: 'GRAVEL (DIRT)',   badgeClass: 'gravel',  icon: '🏜️' },
    { name: 'Snow / Ice (Low Grip)', mu: 0.18, minZ:   60, maxZ:  220, color: 0xd8ecf8, rough: 0.05, metal: 0.40, label: 'SNOW / ICE',     badgeClass: 'snow',    icon: '❄️' },
    { name: 'Gravel (Loose Dirt)',  mu: 0.60, minZ:  220, maxZ:  340, color: 0x7c5a3a, rough: 0.98, metal: 0.02, label: 'GRAVEL (DIRT)',   badgeClass: 'gravel',  icon: '🏜️' },
    { name: 'Asphalt (Dry Tarmac)', mu: 1.05, minZ:  340, maxZ:  500, color: 0x24272c, rough: 0.85, metal: 0.05, label: 'ASPHALT (DRY)', badgeClass: 'asphalt', icon: '🏁' },
  ];

  // --- Scene, Renderer, Cameras ---
  const container = document.getElementById('canvas-container');
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0f18);
  scene.fog = new THREE.FogExp2(0x0a0f18, 0.0035);

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  container.appendChild(renderer.domElement);

  // Cameras: 105° Wide-Angle Hood Cam & Chase Orbit Cam
  const aspect = window.innerWidth / window.innerHeight;
  const hoodCam = new THREE.PerspectiveCamera(105, aspect, 0.05, 1200); // 105 degree wide action lens
  const chaseCam = new THREE.PerspectiveCamera(72, aspect, 0.1, 1500);
  let activeCam = hoodCam;
  let isHoodCam = true;

  // --- Lighting ---
  const ambientLight = new THREE.AmbientLight(0xdde8f8, 0.65);
  scene.add(ambientLight);

  const sunLight = new THREE.DirectionalLight(0xfffaed, 1.3);
  sunLight.position.set(80, 140, 80);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.width = 2048;
  sunLight.shadow.mapSize.height = 2048;
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 400;
  sunLight.shadow.camera.left = -60;
  sunLight.shadow.camera.right = 60;
  sunLight.shadow.camera.top = 60;
  sunLight.shadow.camera.bottom = -60;
  scene.add(sunLight);

  // --- Closed Loop Rallycross Circuit Definition ---
  const TRACK_WAYPOINTS = [
    { x:   0.0, y:  0.0, z: -170.0, surfIdx: 0, w: 22.0 },
    { x:   0.0, y:  0.1, z: -110.0, surfIdx: 0, w: 22.0 },
    { x:   0.0, y:  0.4, z:  -40.0, surfIdx: 0, w: 22.0 },
    { x:   0.0, y:  0.0, z:   25.0, surfIdx: 0, w: 22.0 },
    // Turn 1: High-Speed Sweeper into Gravel (Tabletop Jump)
    { x:  22.0, y:  1.6, z:   85.0, surfIdx: 1, w: 20.0 },
    { x:  58.0, y:  3.8, z:  135.0, surfIdx: 1, w: 20.0 }, // Jump Crest
    { x: 105.0, y:  1.9, z:  158.0, surfIdx: 1, w: 20.0 }, // Landing
    // Turn 2: Gravel Infield Horseshoe
    { x: 155.0, y:  0.9, z:  140.0, surfIdx: 1, w: 20.0 },
    { x: 185.0, y:  0.4, z:   95.0, surfIdx: 1, w: 20.0 },
    { x: 175.0, y:  0.1, z:   35.0, surfIdx: 1, w: 20.0 },
    // Turn 3: Technical Snow/Ice S-Curves
    { x: 145.0, y: -0.7, z:  -15.0, surfIdx: 2, w: 20.0 },
    { x: 105.0, y: -1.4, z:  -60.0, surfIdx: 2, w: 20.0 },
    { x:  65.0, y: -0.7, z:  -95.0, surfIdx: 2, w: 20.0 },
    { x:  35.0, y: -0.1, z: -135.0, surfIdx: 2, w: 20.0 },
    // Turn 4: Final Asphalt Hairpin
    { x:  15.0, y:  0.0, z: -165.0, surfIdx: 0, w: 22.0 },
  ];

  function catmullRom(p0, p1, p2, p3, t) {
    const t2 = t * t, t3 = t2 * t;
    const f0 = -0.5 * t3 + t2 - 0.5 * t;
    const f1 = 1.5 * t3 - 2.5 * t2 + 1.0;
    const f2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
    const f3 = 0.5 * t3 - 0.5 * t2;
    return {
      x: p0.x * f0 + p1.x * f1 + p2.x * f2 + p3.x * f3,
      y: p0.y * f0 + p1.y * f1 + p2.y * f2 + p3.y * f3,
      z: p0.z * f0 + p1.z * f1 + p2.z * f2 + p3.z * f3,
    };
  }

  const trackSplineNodes = [];
  const N = TRACK_WAYPOINTS.length;
  for (let i = 0; i < N; i++) {
    const p0 = TRACK_WAYPOINTS[(i + N - 1) % N];
    const p1 = TRACK_WAYPOINTS[i];
    const p2 = TRACK_WAYPOINTS[(i + 1) % N];
    const p3 = TRACK_WAYPOINTS[(i + 2) % N];
    for (let s = 0; s < 12; s++) {
      const t = s / 12;
      const pt = catmullRom(p0, p1, p2, p3, t);
      const surfIdx = t < 0.5 ? p1.surfIdx : p2.surfIdx;
      const width = p1.w * (1 - t) + p2.w * t;
      trackSplineNodes.push({ pos: new THREE.Vector3(pt.x, pt.y, pt.z), surfIdx, width });
    }
  }

  function getTrackHeight(x, z) {
    const baseTerrain = Math.sin(x * 0.015) * Math.cos(z * 0.015) * 2.5 + Math.cos(x * 0.035 + 1.2) * Math.sin(z * 0.035) * 0.8 - 0.5;
    let minDistSq = Infinity, closestY = 0, trackW = 20;
    for (let node of trackSplineNodes) {
      const dx = x - node.pos.x, dz = z - node.pos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < minDistSq) {
        minDistSq = dSq;
        closestY = node.pos.y;
        trackW = node.width;
      }
    }
    const dist = Math.sqrt(minDistSq);
    const halfW = trackW * 0.5 + 4.0;
    if (dist < halfW) {
      const blend = Math.min(1.0, dist / halfW);
      return closestY * (1 - blend * blend) + baseTerrain * (blend * blend);
    }
    return baseTerrain;
  }

  function getSurfaceAt(x, z) {
    let minDistSq = Infinity, surfIdx = 0;
    for (let node of trackSplineNodes) {
      const dx = x - node.pos.x, dz = z - node.pos.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < minDistSq) {
        minDistSq = dSq;
        surfIdx = node.surfIdx;
      }
    }
    return Math.sqrt(minDistSq) > 16.0 ? SURFACES[1] : SURFACES[surfIdx];
  }

  // Generate 3D Road Quads & Curbs
  const totalSplineNodes = trackSplineNodes.length;
  const surfMaterials = [
    new THREE.MeshStandardMaterial({ color: 0x222226, roughness: 0.85, metalness: 0.05 }), // Asphalt
    new THREE.MeshStandardMaterial({ color: 0x8a6040, roughness: 0.98, metalness: 0.02 }), // Gravel
    new THREE.MeshStandardMaterial({ color: 0xd8eeff, roughness: 0.15, metalness: 0.35 }), // Snow/Ice
  ];
  const redCurbMat = new THREE.MeshStandardMaterial({ color: 0xdd2222, roughness: 0.7 });
  const whiteCurbMat = new THREE.MeshStandardMaterial({ color: 0xf5f5f5, roughness: 0.6 });

  for (let i = 0; i < totalSplineNodes; i++) {
    const curr = trackSplineNodes[i];
    const next = trackSplineNodes[(i + 1) % totalSplineNodes];
    const fwd = next.pos.clone().sub(curr.pos).normalize();
    const up = new THREE.Vector3(0, 1, 0);
    const rightCurr = fwd.clone().cross(up).normalize().multiplyScalar(curr.width * 0.5);
    const rightNext = fwd.clone().cross(up).normalize().multiplyScalar(next.width * 0.5);

    const v0 = curr.pos.clone().sub(rightCurr);
    const v1 = curr.pos.clone().add(rightCurr);
    const v2 = next.pos.clone().sub(rightNext);
    const v3 = next.pos.clone().add(rightNext);

    const roadGeo = new THREE.BufferGeometry();
    const vertices = new Float32Array([
      v0.x, v0.y, v0.z,  v1.x, v1.y, v1.y,  v2.x, v2.y, v2.z,
      v2.x, v2.y, v2.z,  v1.x, v1.y, v1.y,  v3.x, v3.y, v3.z
    ]);
    roadGeo.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
    roadGeo.computeVertexNormals();

    const roadMesh = new THREE.Mesh(roadGeo, surfMaterials[curr.surfIdx]);
    roadMesh.receiveShadow = true;
    scene.add(roadMesh);

    // Curbs
    const curbW = 1.4, curbH = 0.16;
    const curbMat = (Math.floor(i / 2) % 2 === 0) ? redCurbMat : whiteCurbMat;
    const latVec = fwd.clone().cross(up).normalize();

    // Left Curb
    const l0 = v0.clone().sub(latVec.clone().multiplyScalar(curbW)).add(new THREE.Vector3(0, curbH, 0));
    const l1 = v0.clone().add(new THREE.Vector3(0, curbH, 0));
    const l2 = v2.clone().sub(latVec.clone().multiplyScalar(curbW)).add(new THREE.Vector3(0, curbH, 0));
    const l3 = v2.clone().add(new THREE.Vector3(0, curbH, 0));

    const leftCurbGeo = new THREE.BufferGeometry();
    leftCurbGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      l0.x, l0.y, l0.z,  l1.x, l1.y, l1.z,  l2.x, l2.y, l2.z,
      l2.x, l2.y, l2.z,  l1.x, l1.y, l1.z,  l3.x, l3.y, l3.z
    ]), 3));
    leftCurbGeo.computeVertexNormals();
    scene.add(new THREE.Mesh(leftCurbGeo, curbMat));
  }

  // 3D Rolling Terrain
  const terrainGeo = new THREE.PlaneGeometry(550, 550, 40, 40);
  terrainGeo.rotateX(-Math.PI / 2);
  const posAttr = terrainGeo.attributes.position;
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i) + 60;
    const z = posAttr.getZ(i);
    posAttr.setX(i, x);
    posAttr.setY(i, getTrackHeight(x, z) - 0.08);
  }
  terrainGeo.computeVertexNormals();
  const terrainMat = new THREE.MeshStandardMaterial({ color: 0x22401c, roughness: 0.95 });
  const terrain = new THREE.Mesh(terrainGeo, terrainMat);
  terrain.receiveShadow = true;
  scene.add(terrain);

  // Track Start Banner Arch
  const bannerGeo = new THREE.BoxGeometry(26, 1.2, 0.6);
  const bannerMat = new THREE.MeshStandardMaterial({ color: 0xffcc00, metalness: 0.6, roughness: 0.3 });
  const banner = new THREE.Mesh(bannerGeo, bannerMat);
  banner.position.set(0, 6.0, -150);
  scene.add(banner);

  const bannerPillarGeo = new THREE.CylinderGeometry(0.35, 0.35, 6.5);
  const pillarMat = new THREE.MeshStandardMaterial({ color: 0x444444 });
  const pLeft = new THREE.Mesh(bannerPillarGeo, pillarMat);
  pLeft.position.set(-12, 3.25, -150);
  scene.add(pLeft);
  const pRight = new THREE.Mesh(bannerPillarGeo, pillarMat);
  pRight.position.set(12, 3.25, -150);
  scene.add(pRight);

  // --- Vehicle Physics Model & Assembly ---
  const carRoot = new THREE.Group();
  carRoot.position.set(0, 0.65, -160);
  scene.add(carRoot);

  // 1. Chassis Body Mesh
  const bodyGeo = new THREE.BoxGeometry(1.9, 0.55, 4.2);
  const bodyMat = new THREE.MeshStandardMaterial({
    color: 0xdd1824, // Rally Red
    metalness: 0.7,
    roughness: 0.25,
    clearcoat: 0.6,
    clearcoatRoughness: 0.1
  });
  const bodyMesh = new THREE.Mesh(bodyGeo, bodyMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  carRoot.add(bodyMesh);

  // 2. Cabin / Windshield
  const cabinGeo = new THREE.BoxGeometry(1.5, 0.5, 2.0);
  const cabinMat = new THREE.MeshStandardMaterial({ color: 0x111622, metalness: 0.8, roughness: 0.2 });
  const cabinMesh = new THREE.Mesh(cabinGeo, cabinMat);
  cabinMesh.position.set(0, 0.45, -0.2);
  cabinMesh.castShadow = true;
  carRoot.add(cabinMesh);

  // 3. Rear Spoiler
  const wingGeo = new THREE.BoxGeometry(1.8, 0.08, 0.4);
  const wingMesh = new THREE.Mesh(wingGeo, bodyMat);
  wingMesh.position.set(0, 0.55, -1.9);
  carRoot.add(wingMesh);

  // 4. Headlights with spot cones
  const headGeo = new THREE.BoxGeometry(0.35, 0.15, 0.1);
  const headMat = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xaaccff, emissiveIntensity: 1.2 });
  const hlLeft = new THREE.Mesh(headGeo, headMat);
  hlLeft.position.set(-0.65, 0.05, 2.11);
  carRoot.add(hlLeft);
  const hlRight = new THREE.Mesh(headGeo, headMat);
  hlRight.position.set(0.65, 0.05, 2.11);
  carRoot.add(hlRight);

  // Mount Hood Camera on Front Bumper / Hood (105° FOV)
  hoodCam.position.set(0, 0.48, 1.5);
  carRoot.add(hoodCam);

  // Wheel Meshes & Suspension Configuration
  const wheelRadius = 0.35;
  const wheelWidth = 0.28;
  const restLength = 0.65;
  const stiffness = 32000.0;
  const damping = 2800.0;

  const wheelGeo = new THREE.CylinderGeometry(wheelRadius, wheelRadius, wheelWidth, 24);
  wheelGeo.rotateZ(Math.PI / 2);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x181818, roughness: 0.85 });
  const rimMat = new THREE.MeshStandardMaterial({ color: 0xd0d4dc, metalness: 0.8, roughness: 0.3 });

  const wheelConfigs = [
    { name: 'FL', mount: new THREE.Vector3(-0.95, 0.0,  1.35), isFront: true },
    { name: 'FR', mount: new THREE.Vector3( 0.95, 0.0,  1.35), isFront: true },
    { name: 'RL', mount: new THREE.Vector3(-0.95, 0.0, -1.35), isFront: false },
    { name: 'RR', mount: new THREE.Vector3( 0.95, 0.0, -1.35), isFront: false },
  ];

  const wheels = wheelConfigs.map((cfg) => {
    const group = new THREE.Group();
    const mesh = new THREE.Mesh(wheelGeo, wheelMat);
    mesh.castShadow = true;
    group.add(mesh);

    // Hub rim
    const rimGeo = new THREE.CylinderGeometry(wheelRadius * 0.55, wheelRadius * 0.55, wheelWidth * 1.02, 16);
    rimGeo.rotateZ(Math.PI / 2);
    const rimMesh = new THREE.Mesh(rimGeo, rimMat);
    group.add(rimMesh);

    carRoot.add(group);
    return {
      localMount: cfg.mount.clone(),
      restLength,
      stiffness,
      damping,
      radius: wheelRadius,
      isFront: cfg.isFront,
      compression: 0,
      angularSpin: 0,
      group: group
    };
  });

  // --- Vehicle Physics State ---
  const car = {
    mass: 1250.0,
    velocity: new THREE.Vector3(0, 0, 0),
    prevVelocity: new THREE.Vector3(0, 0, 0),
    angularVelocity: new THREE.Vector3(0, 0, 0),
    steeringAngle: 0,
    throttle: 0,
    brake: 0,
    handbrake: false,
    driveTorque: 9500.0,
    brakeTorque: 15000.0,
  };

  // --- Virtual 6-DOF IMU Sensor State (Mounted at CG) ---
  const imu = {
    accelBody: new THREE.Vector3(0, 9.81, 0), // m/s^2 specific force
    gyroBody: new THREE.Vector3(0, 0, 0),    // rad/s body rates
    speedKmh: 0,
    lateralG: 0,
    longitudinalG: 0,
    currentSurface: SURFACES[0],
    compression: [0, 0, 0, 0]
  };

  // --- Particle Systems for Gravel Dust / Snow Spray ---
  const particleCount = 250;
  const pGeo = new THREE.BufferGeometry();
  const pPositions = new Float32Array(particleCount * 3);
  const pVelocities = [];
  const pLifetimes = new Float32Array(particleCount);

  for (let i = 0; i < particleCount; i++) {
    pPositions[i * 3 + 0] = 0;
    pPositions[i * 3 + 1] = -1000;
    pPositions[i * 3 + 2] = 0;
    pVelocities.push(new THREE.Vector3());
    pLifetimes[i] = 0;
  }
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPositions, 3));
  const pMat = new THREE.PointsMaterial({
    color: 0xd8c8b0,
    size: 0.6,
    transparent: true,
    opacity: 0.6,
    blending: THREE.NormalBlending
  });
  const particleSystem = new THREE.Points(pGeo, pMat);
  scene.add(particleSystem);

  let nextParticleIdx = 0;
  function spawnDust(pos, vel, colorHex) {
    pMat.color.setHex(colorHex);
    pPositions[nextParticleIdx * 3 + 0] = pos.x + (Math.random() - 0.5) * 0.4;
    pPositions[nextParticleIdx * 3 + 1] = pos.y + 0.1;
    pPositions[nextParticleIdx * 3 + 2] = pos.z + (Math.random() - 0.5) * 0.4;
    pVelocities[nextParticleIdx].copy(vel).multiplyScalar(0.3).add(new THREE.Vector3((Math.random() - 0.5) * 2, Math.random() * 2 + 1, (Math.random() - 0.5) * 2));
    pLifetimes[nextParticleIdx] = 1.0;
    nextParticleIdx = (nextParticleIdx + 1) % particleCount;
  }

  // --- User Input System ---
  const keys = {};
  window.addEventListener('keydown', (e) => {
    keys[e.code] = true;

    // Toggle Camera with 'C'
    if (e.code === 'KeyC') {
      isHoodCam = !isHoodCam;
      activeCam = isHoodCam ? hoodCam : chaseCam;
      document.getElementById('cam-name').textContent = isHoodCam ? '105° Hood' : 'Chase Orbit';
    }

    // Reset Vehicle with 'R'
    if (e.code === 'KeyR') {
      resetVehicle();
    }
  });

  window.addEventListener('keyup', (e) => {
    keys[e.code] = false;
  });

  function resetVehicle() {
    carRoot.position.set(0, 0.65, -160);
    carRoot.quaternion.identity();
    car.velocity.set(0, 0, 0);
    car.prevVelocity.set(0, 0, 0);
    car.angularVelocity.set(0, 0, 0);
    car.steeringAngle = 0;
    car.throttle = 0;
    car.brake = 0;
    car.handbrake = false;
  }

  // --- Physics Update Loop ---
  const gravity = new THREE.Vector3(0, -9.81, 0);
  const upVec = new THREE.Vector3(0, 1, 0);
  const forwardVec = new THREE.Vector3(0, 0, 1);
  const rightVec = new THREE.Vector3(1, 0, 0);

  function updatePhysics(dt) {
    if (dt <= 0 || dt > 0.1) return;

    // Speed-sensitive steering: agile at low speeds, stable at high speeds
    const speedMps = car.velocity.length();
    const speedFactor = Math.max(0.42, Math.min(1.0, 1.0 - (speedMps / 50.0)));
    const maxSteer = 0.52 * speedFactor;

    let targetSteer = 0;
    if (keys['KeyA'] || keys['ArrowLeft']) targetSteer += maxSteer;
    if (keys['KeyD'] || keys['ArrowRight']) targetSteer -= maxSteer;
    car.steeringAngle += (targetSteer - car.steeringAngle) * Math.min(1.0, 14.0 * dt);

    let targetThrottle = 0;
    let targetBrake = 0;
    if (keys['KeyW'] || keys['ArrowUp']) targetThrottle = 1.0;
    if (keys['KeyS'] || keys['ArrowDown']) targetBrake = 1.0;
    car.throttle = targetThrottle;
    car.brake = targetBrake;
    car.handbrake = !!keys['Space'];

    // Backup velocity for IMU specific force
    car.prevVelocity.copy(car.velocity);

    const carRot = carRoot.quaternion;
    const carPos = carRoot.position;

    const fwd = forwardVec.clone().applyQuaternion(carRot);
    const rgt = rightVec.clone().applyQuaternion(carRot);
    const up = upVec.clone().applyQuaternion(carRot);

    let totalForce = gravity.clone().multiplyScalar(car.mass);
    let totalTorque = new THREE.Vector3();

    // Query active surface friction beneath vehicle
    const activeSurface = getSurfaceAt(carPos.x, carPos.z);
    const currentMu = activeSurface.mu;
    imu.currentSurface = activeSurface;

    // 4WD torque distribution (45% Front, 55% Rear for balanced rally AWD)
    const totalDrive = car.throttle * (car.driveTorque || 8500.0);
    const brakePerWheel = (car.brake * car.brakeTorque) / 4.0;

    wheels.forEach((wheel, idx) => {
      const mountWorld = wheel.localMount.clone().applyQuaternion(carRot).add(carPos);
      const arm = mountWorld.clone().sub(carPos);
      const wheelVel = car.velocity.clone().add(car.angularVelocity.clone().cross(arm));

      // Query 3D terrain elevation and jump bumps per wheel
      const groundY = getTrackHeight(mountWorld.x, mountWorld.z);
      const hitDist = mountWorld.y - wheel.radius - groundY;
      const maxTravel = wheel.restLength;

      if (hitDist < maxTravel) {
        // Spring + Damper suspension force
        const compression = Math.max(0.0, Math.min(maxTravel * 1.2, maxTravel - hitDist));
        wheel.compression = compression;
        imu.compression[idx] = compression;

        const suspVel = wheelVel.dot(up);
        const normalForceMag = Math.max(0.0, compression * wheel.stiffness - suspVel * wheel.damping);
        const normalForce = up.clone().multiplyScalar(normalForceMag);

        // Wheel steering orientation
        const wheelSteerRot = wheel.isFront ? new THREE.Quaternion().setFromAxisAngle(up, car.steeringAngle) : new THREE.Quaternion();
        const wheelFwd = fwd.clone().applyQuaternion(wheelSteerRot);
        const wheelRgt = rgt.clone().applyQuaternion(wheelSteerRot);

        // Slip velocities
        const slipLon = wheelVel.dot(wheelFwd);
        const slipLat = wheelVel.dot(wheelRgt);

        wheel.angularSpin += (slipLon / wheel.radius) * dt;

        // Peak friction budget
        const maxTraction = currentMu * normalForceMag;

        // Drive force split (45% front, 55% rear)
        const wheelDrive = wheel.isFront ? totalDrive * 0.45 * 0.5 : totalDrive * 0.55 * 0.5;

        let fLon = wheelDrive - brakePerWheel * Math.sign(slipLon);
        if (car.handbrake && !wheel.isFront) {
          fLon = -Math.sign(slipLon) * maxTraction * 0.90;
        } else if (car.throttle === 0 && car.brake === 0) {
          fLon -= slipLon * 100.0; // Engine braking drag
        }

        // Pacejka curve for lateral grip
        const slipAngle = Math.atan2(-slipLat, Math.abs(slipLon) + 0.8);
        const pacejkaShape = Math.sin(1.40 * Math.atan(9.0 * slipAngle));
        let fLat = maxTraction * pacejkaShape;

        if (car.handbrake && !wheel.isFront) {
          fLat *= 0.35; // Handbrake drift release
        }

        // Friction Circle Vector Clamping
        const tireForceMag = Math.sqrt(fLon * fLon + fLat * fLat);
        if (tireForceMag > maxTraction && tireForceMag > 1e-4) {
          const scale = maxTraction / tireForceMag;
          fLon *= scale;
          fLat *= scale;

          // Spawn drift particles
          if (Math.abs(slipLat) > 1.5 || Math.abs(slipLon) > 3.0) {
            const particleCol = activeSurface.mu < 0.3 ? 0xe0f0ff : 0xa08060;
            spawnDust(mountWorld, wheelVel, particleCol);
          }
        }

        const totalWheelForce = normalForce.clone()
          .add(wheelFwd.clone().multiplyScalar(fLon))
          .add(wheelRgt.clone().multiplyScalar(fLat));

        totalForce.add(totalWheelForce);
        totalTorque.add(arm.clone().cross(totalWheelForce));
      } else {
        wheel.compression = 0;
        imu.compression[idx] = 0;
      }

      // Update Visual Wheel transforms
      const currentY = wheel.localMount.y - (wheel.restLength - wheel.compression);
      wheel.group.position.set(wheel.localMount.x, currentY, wheel.localMount.z);
      wheel.group.rotation.y = wheel.isFront ? car.steeringAngle : 0;
      wheel.group.children[0].rotation.x = wheel.angularSpin;
      wheel.group.children[1].rotation.x = wheel.angularSpin;
    });

    // Linear Integration
    const linearAccel = totalForce.clone().divideScalar(car.mass);
    car.velocity.add(linearAccel.clone().multiplyScalar(dt));
    carRoot.position.add(car.velocity.clone().multiplyScalar(dt));

    // Inertia Box Tensor & Angular Integration (stable rally tracking)
    const w = 1.9, h = 0.7, l = 4.2;
    const inertia = new THREE.Vector3(
      (car.mass / 12) * (h * h + l * l),
      (car.mass / 12) * (w * w + l * l) * 0.80,
      (car.mass / 12) * (w * w + h * h)
    );
    const angularAccel = new THREE.Vector3(
      totalTorque.x / inertia.x,
      totalTorque.y / inertia.y,
      totalTorque.z / inertia.z
    );
    car.angularVelocity.add(angularAccel.multiplyScalar(dt));
    car.angularVelocity.multiplyScalar(0.985); // Natural aerodynamic & mechanical damping

    const rotDelta = new THREE.Quaternion().setFromAxisAngle(car.angularVelocity.clone().normalize(), car.angularVelocity.length() * dt);
    carRoot.quaternion.multiplyQuaternions(rotDelta, carRoot.quaternion).normalize();

    // Prevent sinking below floor
    if (carRoot.position.y < 0.2) {
      carRoot.position.y = 0.2;
      car.velocity.y = Math.max(0, car.velocity.y);
    }

    // -------------------------------------------------------------
    // 6-DOF IMU Sensor (Strapdown calculation at Center of Gravity)
    // -------------------------------------------------------------
    const invRot = carRoot.quaternion.clone().invert();

    // Specific Force = a_linear - g_world (Accelerometer measures inertia - gravity)
    const linAccelWorld = car.velocity.clone().sub(car.prevVelocity).divideScalar(dt);
    const specificForceWorld = linAccelWorld.clone().sub(gravity);

    imu.accelBody = specificForceWorld.clone().applyQuaternion(invRot);
    imu.gyroBody = car.angularVelocity.clone().applyQuaternion(invRot);
    imu.speedKmh = car.velocity.length() * 3.6;
    imu.lateralG = imu.accelBody.x / 9.81;
    imu.longitudinalG = imu.accelBody.z / 9.81;
  }

  // --- Particle Updates ---
  function updateParticles(dt) {
    const pos = pGeo.attributes.position.array;
    for (let i = 0; i < particleCount; i++) {
      if (pLifetimes[i] > 0) {
        pLifetimes[i] -= dt * 1.5;
        pos[i * 3 + 0] += pVelocities[i].x * dt;
        pos[i * 3 + 1] += pVelocities[i].y * dt;
        pos[i * 3 + 2] += pVelocities[i].z * dt;
        if (pLifetimes[i] <= 0) {
          pos[i * 3 + 1] = -1000;
        }
      }
    }
    pGeo.attributes.position.needsUpdate = true;
  }

  // --- Chase Camera Follow ---
  function updateChaseCamera(dt) {
    if (isHoodCam) return;

    const carPos = carRoot.position;
    const carBack = forwardVec.clone().applyQuaternion(carRoot.quaternion).negate();
    const targetCamPos = carPos.clone().add(carBack.clone().multiplyScalar(7.5)).add(new THREE.Vector3(0, 2.8, 0));

    chaseCam.position.lerp(targetCamPos, Math.min(1.0, 8.0 * dt));
    chaseCam.lookAt(carPos.clone().add(new THREE.Vector3(0, 0.8, 0)));
  }

  // --- HUD & Telemetry Updates ---
  const valAx = document.getElementById('val-ax');
  const valAxG = document.getElementById('val-ax-g');
  const valAy = document.getElementById('val-ay');
  const valAyG = document.getElementById('val-ay-g');
  const valAz = document.getElementById('val-az');
  const valAzG = document.getElementById('val-az-g');
  const valGx = document.getElementById('val-gx');
  const valGy = document.getElementById('val-gy');
  const valGz = document.getElementById('val-gz');
  const valSpeed = document.getElementById('val-speed');
  const barFL = document.getElementById('bar-fl');
  const barFR = document.getElementById('bar-fr');
  const barRL = document.getElementById('bar-rl');
  const barRR = document.getElementById('bar-rr');
  const surfaceBadge = document.getElementById('surface-badge');
  const surfaceName = document.getElementById('surface-name');
  const surfaceMu = document.getElementById('surface-mu');
  const surfaceIcon = document.getElementById('surface-icon');
  const tractionBar = document.getElementById('traction-bar');
  const carTracker = document.getElementById('car-tracker');

  const ggCanvas = document.getElementById('gg-canvas');
  const ggCtx = ggCanvas.getContext('2d');

  function drawGGDiagram() {
    const w = ggCanvas.width;
    const h = ggCanvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const scale = (w * 0.42) / 1.5; // 1.5 G max ring

    ggCtx.clearRect(0, 0, w, h);

    // Reference Rings (0.5G, 1.0G, 1.5G)
    [0.5, 1.0, 1.5].forEach(g => {
      ggCtx.beginPath();
      ggCtx.arc(cx, cy, g * scale, 0, Math.PI * 2);
      ggCtx.strokeStyle = g === 1.0 ? 'rgba(0, 255, 170, 0.4)' : 'rgba(255, 255, 255, 0.12)';
      ggCtx.lineWidth = 1;
      ggCtx.stroke();
    });

    // Crosshairs
    ggCtx.beginPath();
    ggCtx.moveTo(cx, 10); ggCtx.lineTo(cx, h - 10);
    ggCtx.moveTo(10, cy); ggCtx.lineTo(w - 10, cy);
    ggCtx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
    ggCtx.stroke();

    // Friction Limit Ellipse for current surface
    const muRadius = imu.currentSurface.mu * scale;
    ggCtx.beginPath();
    ggCtx.arc(cx, cy, muRadius, 0, Math.PI * 2);
    ggCtx.strokeStyle = 'rgba(255, 208, 0, 0.6)';
    ggCtx.setLineDash([4, 4]);
    ggCtx.stroke();
    ggCtx.setLineDash([]);

    // Live G-Force Vector Dot
    const dotX = cx + Math.max(-1.5, Math.min(1.5, imu.lateralG)) * scale;
    const dotY = cy - Math.max(-1.5, Math.min(1.5, imu.longitudinalG)) * scale;

    ggCtx.beginPath();
    ggCtx.arc(dotX, dotY, 5, 0, Math.PI * 2);
    ggCtx.fillStyle = '#00f0ff';
    ggCtx.shadowColor = '#00f0ff';
    ggCtx.shadowBlur = 10;
    ggCtx.fill();
    ggCtx.shadowBlur = 0;
  }

  function updateHUD() {
    const fmt = (v) => (v >= 0 ? '+' : '') + v.toFixed(2);

    valAx.textContent = `${fmt(imu.accelBody.x)} m/s²`;
    valAxG.textContent = `(${fmt(imu.lateralG)} G)`;
    valAy.textContent = `${fmt(imu.accelBody.y)} m/s²`;
    valAyG.textContent = `(${fmt(imu.accelBody.y / 9.81)} G)`;
    valAz.textContent = `${fmt(imu.accelBody.z)} m/s²`;
    valAzG.textContent = `(${fmt(imu.longitudinalG)} G)`;

    valGx.textContent = `${fmt(imu.gyroBody.x)} rad/s`;
    valGy.textContent = `${fmt(imu.gyroBody.y)} rad/s`;
    valGz.textContent = `${fmt(imu.gyroBody.z)} rad/s`;

    valSpeed.textContent = Math.round(imu.speedKmh);

    // Suspension Bars
    barFL.style.width = `${Math.min(100, (imu.compression[0] / 0.65) * 100)}%`;
    barFR.style.width = `${Math.min(100, (imu.compression[1] / 0.65) * 100)}%`;
    barRL.style.width = `${Math.min(100, (imu.compression[2] / 0.65) * 100)}%`;
    barRR.style.width = `${Math.min(100, (imu.compression[3] / 0.65) * 100)}%`;

    // Surface Badge
    const surf = imu.currentSurface;
    surfaceBadge.className = `surface-badge ${surf.badgeClass}`;
    surfaceName.textContent = surf.label;
    surfaceMu.textContent = `COEFFICIENT μ = ${surf.mu.toFixed(2)}`;
    surfaceIcon.textContent = surf.icon;

    // Traction Reserve Meter
    const totalG = Math.sqrt(imu.lateralG * imu.lateralG + imu.longitudinalG * imu.longitudinalG);
    const gripUsed = Math.min(1.0, totalG / (surf.mu || 1.0));
    tractionBar.style.width = `${Math.round((1.0 - gripUsed) * 100)}%`;

    // Track ribbon active highlight
    SURFACES.forEach((s, idx) => {
      const el = document.getElementById(`seg-${idx}`);
      if (el) {
        if (s === surf) el.classList.add('active');
        else el.classList.remove('active');
      }
    });

    drawGGDiagram();
  }

  // --- Animation Loop ---
  let lastTime = performance.now();

  function animate(now) {
    requestAnimationFrame(animate);

    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;

    // Run sub-stepped physics for numerical stability
    const subSteps = 3;
    const subDt = dt / subSteps;
    for (let s = 0; s < subSteps; s++) {
      updatePhysics(subDt);
    }

    updateParticles(dt);
    updateChaseCamera(dt);
    updateHUD();

    renderer.render(scene, activeCam);
  }

  requestAnimationFrame(animate);

  // Resize Handler
  window.addEventListener('resize', () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const a = w / h;
    hoodCam.aspect = a;
    hoodCam.updateProjectionMatrix();
    chaseCam.aspect = a;
    chaseCam.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
})();
