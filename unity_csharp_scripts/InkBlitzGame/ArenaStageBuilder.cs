// ArenaStageBuilder.cs — 180-degree rotationally symmetric 3D BlitzCore/Turf smooth manifold arena builder
using System.Collections.Generic;
using UnityEngine;
using UniversalBrain3D;

namespace InkBlitz3D
{
    public class ArenaStageBuilder : MonoBehaviour
    {
        [Header("Stage Materials & Persistent Meshes (Optional Assets)")]
        public Material defaultFloorMaterial;
        public Material wallMaterial;
        public Material coverMaterial;
        public Material teamAPedestalMaterial;
        public Material teamBPedestalMaterial;
        public Material objectiveMaterial;
        public Material objectiveShieldMaterial;
        public Material deflectOrbCoreMaterial;
        public Material deflectOrbHaloMaterial;
        public Mesh sharedTerrainMeshAsset;
        public Mesh sharedPedestalBevelMeshAsset;

        [Header("Runtime Paintable Floor Renderers")]
        public List<MeshRenderer> paintableFloorRenderers = new List<MeshRenderer>();

        private static Mesh s_cachedRuntimeTerrainMesh;
        private static Mesh s_cachedRuntimeTerrainMeshStage2;
        private static Mesh s_cachedRuntimeTerrainMeshStage3;
        private static Mesh s_cachedRuntimeWallMeshStage3;
        private static Mesh s_cachedRuntimeOvalIslandMesh;
        private static Mesh s_cachedRuntimePedestalMesh;
        private static Material s_fallbackWallMat;
        private static Material s_fallbackCoverMat;

        private static Material GetFallbackWallMaterial()
        {
            if (s_fallbackWallMat == null)
            {
                Shader sh = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
                s_fallbackWallMat = new Material(sh) { name = "FallbackStageWallMat" };
                InkBlitzInkPalettes.ApplyMatteColor(s_fallbackWallMat, new Color(0.56f, 0.59f, 0.64f, 1f));
            }
            return s_fallbackWallMat;
        }

        private static Material GetFallbackCoverMaterial()
        {
            if (s_fallbackCoverMat == null)
            {
                Shader sh = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
                s_fallbackCoverMat = new Material(sh) { name = "FallbackStageCoverMat" };
                InkBlitzInkPalettes.ApplyMatteColor(s_fallbackCoverMat, new Color(0.68f, 0.71f, 0.75f, 1f));
            }
            return s_fallbackCoverMat;
        }

        // =========================================================================================
        // 180-Degree Symmetric C1-Smooth 2.5D Terrain Heightfield (Zero Cliffs, Trenches, or Stairs)
        // =========================================================================================

        private static float SmoothStep01(float t)
        {
            t = Mathf.Clamp01(t);
            // C2 curvature-continuous quintic smootherstep (zero derivative & zero curvature jump at toe/crest!)
            return t * t * t * (t * (t * 6f - 15f) + 10f);
        }

        private static float SmoothMax(float a, float b, float k)
        {
            if (k <= 1e-5f) return Mathf.Max(a, b);
            float h = Mathf.Max(k - Mathf.Abs(a - b), 0f) / k;
            return Mathf.Max(a, b) + h * h * k * 0.25f;
        }

        private static float EvalSmoothPlateau(
            float x, float z,
            float minX, float maxX, float minZ, float maxZ,
            float wNegX, float wPosX, float wNegZ, float wPosZ,
            float topH)
        {
            float ux = 0f;
            if (x < minX) ux = (minX - x) / Mathf.Max(0.05f, wNegX);
            else if (x > maxX) ux = (x - maxX) / Mathf.Max(0.05f, wPosX);

            float uz = 0f;
            if (z < minZ) uz = (minZ - z) / Mathf.Max(0.05f, wNegZ);
            else if (z > maxZ) uz = (z - maxZ) / Mathf.Max(0.05f, wPosZ);

            float rSq = ux * ux + uz * uz;
            if (rSq >= 1f) return 0f;
            if (rSq <= 0f) return topH;
            float r = Mathf.Sqrt(rSq);
            float s = r * r * r * (r * (r * 6f - 15f) + 10f);
            return topH * (1f - s);
        }

        private static float EvalCenterMoundHeight(float x, float z)
        {
            // Smooth 360-deg accessible central BlitzCore causeway (replaces E/W stairs, stepped corners & boxy plinth)
            float baseMound = EvalSmoothPlateau(
                x, z,
                minX: -0.95f, maxX: 0.95f, minZ: -1.55f, maxZ: 1.55f,
                wNegX: 1.95f, wPosX: 1.95f, wNegZ: 2.65f, wPosZ: 2.65f,
                topH: 0.64f);

            float crown = EvalSmoothPlateau(
                x, z,
                minX: -0.45f, maxX: 0.45f, minZ: -0.45f, maxZ: 0.45f,
                wNegX: 1.35f, wPosX: 1.35f, wNegZ: 1.35f, wPosZ: 1.35f,
                topH: 0.08f);

            return baseMound + crown;
        }

        private static float EvalSpawnTerraceSW(float x, float z)
        {
            // Flush into SW outer walls (x = -12, z = -16) with continuous radial slope fan (zero wall trenches!)
            return EvalSmoothPlateau(
                x, z,
                minX: -13.2f, maxX: -6.0f, minZ: -17.2f, maxZ: -11.6f,
                wNegX: 1.0f, wPosX: 3.3f, wNegZ: 1.0f, wPosZ: 3.3f,
                topH: 0.65f);
        }

        private static float EvalHighGroundWingSE(float x, float z, Vector3 pedSE)
        {
            // Single unified C2-smooth S-curve wing uniting Overlook (1.35m) -> Sky-Bridge -> Goal Citadel (1.18m) with zero seam ripples!
            float tGrade = SmoothStep01((-4.2f - z) / 6.0f);
            float tFlare = SmoothStep01((-2.8f - z) / 7.8f);

            float deckTopH = Mathf.Lerp(1.35f, 1.18f, tGrade);
            float innerMinX = Mathf.Lerp(8.25f, 5.65f, tFlare);
            float innerRampW = Mathf.Lerp(3.25f, 3.75f, tFlare);

            float wingBase = EvalSmoothPlateau(
                x, z,
                minX: innerMinX, maxX: 13.2f, minZ: -17.2f, maxZ: 0.5f,
                wNegX: innerRampW, wPosX: 1.0f, wNegZ: 1.0f, wPosZ: 4.0f,
                topH: deckTopH);

            // Gentle C2 Summit Crown (1.18m -> 1.35m) centered at SE Pedestal (replaces sharp 0.20m UpperMound step!)
            float hSummit = EvalSmoothPlateau(
                x, z,
                minX: pedSE.x - 1.10f, maxX: pedSE.x + 1.10f,
                minZ: pedSE.z - 1.10f, maxZ: pedSE.z + 1.10f,
                wNegX: 1.50f, wPosX: 1.50f, wNegZ: 1.50f, wPosZ: 1.50f,
                topH: 0.17f);

            return wingBase + hSummit;
        }

        private static float SampleStage2TerrainHeightLocal(float lx, float lz, Vector3 pedSE)
        {
            // Stage 2: Occluded Twin-Flank — C2-smooth 180-deg symmetric dual-lane basin + high outer catwalks
            float hSanctum = EvalSmoothPlateau(
                lx, lz,
                minX: -1.35f, maxX: 1.35f, minZ: -1.65f, maxZ: 1.65f,
                wNegX: 2.55f, wPosX: 2.55f, wNegZ: 2.35f, wPosZ: 2.35f,
                topH: 0.44f);

            // Wall-flush SW / NE Spawn Terraces (zero wall trenches!)
            float EvalSpawnS2(float x, float z) => EvalSmoothPlateau(
                x, z,
                minX: -13.2f, maxX: -4.2f, minZ: -17.2f, maxZ: -11.4f,
                wNegX: 1.0f, wPosX: 3.6f, wNegZ: 1.0f, wPosZ: 3.5f,
                topH: 0.65f);

            // Outer Catwalk + SE/NW Citadel Summit (smoothly bridges flank overlook z=+2.8 into SE goal citadel)
            float EvalCatwalkS2(float x, float z)
            {
                float tFlare = SmoothStep01((-3.2f - z) / 7.5f);
                float innerMinX = Mathf.Lerp(8.15f, 4.65f, tFlare);
                float deckTopH = Mathf.Lerp(1.20f, 1.14f, tFlare);
                float catwalk = EvalSmoothPlateau(
                    x, z,
                    minX: innerMinX, maxX: 13.2f, minZ: -17.2f, maxZ: 2.6f,
                    wNegX: 3.65f, wPosX: 1.0f, wNegZ: 1.0f, wPosZ: 3.8f,
                    topH: deckTopH);

                float summit = EvalSmoothPlateau(
                    x, z,
                    minX: pedSE.x - 1.15f, maxX: pedSE.x + 1.15f,
                    minZ: pedSE.z - 1.15f, maxZ: pedSE.z + 1.15f,
                    wNegX: 1.65f, wPosX: 1.65f, wNegZ: 1.65f, wPosZ: 1.65f,
                    topH: 0.14f);
                return catwalk + summit;
            }

            float hSW = EvalSpawnS2(lx, lz);
            float hNE = EvalSpawnS2(-lx, -lz);
            float hCatSE = EvalCatwalkS2(lx, lz);
            float hCatNW = EvalCatwalkS2(-lx, -lz);
            return Mathf.Max(hSanctum, Mathf.Max(Mathf.Max(hSW, hNE), Mathf.Max(hCatSE, hCatNW)));
        }

        // =========================================================================================
        // Stage 3: Organic Non-Rectangular SDF (Hooked Goal Pockets + Grounded Curved Outer Slopes)
        // =========================================================================================

        private static readonly Vector2[] s_s3OuterSlopeW =
        {
            new Vector2(-9.2f, -2.0f),
            new Vector2(-12.4f, -1.0f),
            new Vector2(-14.8f,  2.8f),
            new Vector2(-15.9f,  8.0f),
            new Vector2(-15.7f, 13.8f),
            new Vector2(-13.6f, 19.8f),
            new Vector2(-8.8f,  23.7f),
            new Vector2(-4.0f,  24.6f),
            new Vector2(-1.2f,  23.4f),
        };

        private static readonly Vector2[] s_s3BranchSlopeW =
        {
            new Vector2(-9.2f,  -7.0f),
            new Vector2(-12.5f, -9.8f),
            new Vector2(-13.8f, -15.2f),
            new Vector2(-12.6f, -21.0f),
            new Vector2(-7.8f,  -24.6f),
            new Vector2(-2.2f,  -24.9f),
            new Vector2( 1.2f,  -23.4f),
        };

        private static float SmoothMin(float a, float b, float k)
        {
            if (k <= 1e-5f) return Mathf.Min(a, b);
            float h = Mathf.Clamp01(0.5f + 0.5f * (b - a) / k);
            return Mathf.Lerp(b, a, h) - k * h * (1f - h);
        }

        private static float SdRoundedBox2D(float x, float z, float hx, float hz, float r)
        {
            float qx = Mathf.Abs(x) - (hx - r);
            float qz = Mathf.Abs(z) - (hz - r);
            float ox = Mathf.Max(qx, 0f);
            float oz = Mathf.Max(qz, 0f);
            return Mathf.Sqrt(ox * ox + oz * oz) + Mathf.Min(Mathf.Max(qx, qz), 0f) - r;
        }

        private static float SdCapsule2D(Vector2 p, Vector2 a, Vector2 b, float r)
        {
            Vector2 pa = p - a;
            Vector2 ba = b - a;
            float denom = Mathf.Max(1e-6f, Vector2.Dot(ba, ba));
            float h = Mathf.Clamp01(Vector2.Dot(pa, ba) / denom);
            return (pa - ba * h).magnitude - r;
        }

        private static float EvalPolylineDistAndParam(Vector2 p, Vector2[] pts, bool invertSymmetry, out float uParam)
        {
            float bestDistSq = float.MaxValue;
            float bestArc = 0f;
            float totalArc = 0f;
            for (int i = 0; i < pts.Length - 1; i++)
            {
                Vector2 a = invertSymmetry ? -pts[i] : pts[i];
                Vector2 b = invertSymmetry ? -pts[i + 1] : pts[i + 1];
                Vector2 ba = b - a;
                float segLenSq = Mathf.Max(1e-6f, Vector2.Dot(ba, ba));
                float segLen = Mathf.Sqrt(segLenSq);
                float t = Mathf.Clamp01(Vector2.Dot(p - a, ba) / segLenSq);
                Vector2 diff = (p - a) - ba * t;
                float dSq = Vector2.Dot(diff, diff);
                if (dSq < bestDistSq)
                {
                    bestDistSq = dSq;
                    bestArc = totalArc + segLen * t;
                }
                totalArc += segLen;
            }
            uParam = (totalArc > 1e-4f) ? Mathf.Clamp01(bestArc / totalArc) : 0f;
            return Mathf.Sqrt(bestDistSq);
        }

        private static float EvalStage3HookPocketSdf(Vector2 p)
        {
            // North hooked pocket (shifted +4.0m north for elongated central battle arena):
            // neck rises from central NW (x=-4.4, z=10.8), curves into wide round pocket head (r=3.60m for spacious dual lanes around island) & hooks right to (+5.0, +19.6)
            float neck = SdCapsule2D(p, new Vector2(-4.4f, 10.8f), new Vector2(-5.0f, 17.8f), 2.45f);
            float body = SdCapsule2D(p, new Vector2(-5.0f, 18.6f), new Vector2(0.8f, 19.1f), 3.60f);
            float tip  = SdCapsule2D(p, new Vector2(0.8f, 19.2f), new Vector2(5.1f, 19.6f), 2.65f);
            float gate = SdCapsule2D(p, new Vector2(-1.2f, 20.4f), new Vector2(-1.2f, 23.3f), 1.90f);
            float d = SmoothMin(neck, body, 0.85f);
            d = SmoothMin(d, tip, 0.75f);
            d = SmoothMin(d, gate, 0.65f);
            return d;
        }

        public static float EvalStage3PlayableSdf(float lx, float lz)
        {
            Vector2 p = new Vector2(lx, lz);
            // 1. Elongated rectangular central battle arena (18.8m x 22.4m: gives proper tactical distance & respawn defense window!)
            float dCenter = SdRoundedBox2D(lx, lz, 9.4f, 11.2f, 0.55f);

            // 2. 180-deg symmetric North & South hooked goal pockets
            float dPocketN = EvalStage3HookPocketSdf(p);
            float dPocketS = EvalStage3HookPocketSdf(-p);

            // 3. 180-deg symmetric grounded curved outer embankment slopes (West <-> East)
            float dOuterW = EvalPolylineDistAndParam(p, s_s3OuterSlopeW, false, out _) - 1.85f;
            float dOuterE = EvalPolylineDistAndParam(p, s_s3OuterSlopeW, true, out _) - 1.85f;
            float dBranchW = EvalPolylineDistAndParam(p, s_s3BranchSlopeW, false, out _) - 1.58f;
            float dBranchE = EvalPolylineDistAndParam(p, s_s3BranchSlopeW, true, out _) - 1.58f;

            float d = SmoothMin(dCenter, dPocketN, 0.45f);
            d = SmoothMin(d, dPocketS, 0.45f);
            d = SmoothMin(d, dOuterW, 0.42f);
            d = SmoothMin(d, dOuterE, 0.42f);
            d = SmoothMin(d, dBranchW, 0.38f);
            d = SmoothMin(d, dBranchE, 0.38f);
            return d;
        }

        public static bool IsInsideStage3Playable(float lx, float lz)
        {
            return EvalStage3PlayableSdf(lx, lz) <= 0.0f;
        }

        private static float EvalStage3CurveRampHeight(float distToCenterline, float uParam, float laneHalfWidth, float peakH, float endH)
        {
            // Smooth grounded height profile along curve u in [0, 1]: 0.0 at arena gate -> peakH at outer crest -> endH at pocket back-gate
            float up = SmoothStep01(uParam / 0.48f);
            float down = SmoothStep01((uParam - 0.50f) / 0.50f);
            float profileH = Mathf.Lerp(peakH * up, endH, down);
            // Wide gentle cross-slope fade (6.0m) guarantees walkable minNormalY >= 0.80 everywhere inside playable region
            float crossWeight = 1f - SmoothStep01((distToCenterline - (laneHalfWidth + 0.45f)) / 6.0f);
            return profileH * crossWeight;
        }

        private static float SampleStage3TerrainHeightLocal(float lx, float lz, Vector3 pedA)
        {
            Vector2 p = new Vector2(lx, lz);

            // 1. Gentle central BlitzCore mound
            float hCenter = EvalSmoothPlateau(
                lx, lz,
                minX: -1.35f, maxX: 1.35f, minZ: -1.35f, maxZ: 1.35f,
                wNegX: 2.6f, wPosX: 2.6f, wNegZ: 2.6f, wPosZ: 2.6f,
                topH: 0.42f);

            // 2. Subtle corner spawn pads inside central arena (SE for Team A defending South pocket neck, NW for Team B defending North pocket neck)
            float EvalSpawnS3(float x, float z) => EvalSmoothPlateau(
                x, z,
                minX: 6.0f, maxX: 8.4f, minZ: -10.0f, maxZ: -7.6f,
                wNegX: 2.2f, wPosX: 1.8f, wNegZ: 1.8f, wPosZ: 2.2f,
                topH: 0.25f);

            // 3. Hooked Goal Pocket elevation (rises gently from 0.0m arena up neck to 0.45m pocket floor & 0.83m goal crown)
            float EvalPocketHeightS3(Vector2 q, Vector2 pedPos)
            {
                float neckRise = SmoothStep01((q.y - 10.8f) / 5.8f) * (1f - SmoothStep01((Mathf.Abs(q.x + 0.8f) - 9.4f) / 3.6f));
                float pocketDeck = 0.45f * neckRise;
                float dPed = (q - pedPos).magnitude;
                float pedCrown = 0.38f * (1f - SmoothStep01((dPed - 1.15f) / 3.25f));
                return pocketDeck + pedCrown;
            }

            Vector2 pedB2 = new Vector2(-pedA.x, -pedA.z);
            float hPocketN = EvalPocketHeightS3(p, pedB2);
            float hPocketS = EvalPocketHeightS3(-p, pedB2);

            // 4. Grounded Curved Outer Embankment Slopes (180-deg symmetric, solid all the way down to y=-1.45m)
            float dOuterW = EvalPolylineDistAndParam(p, s_s3OuterSlopeW, false, out float uOuterW);
            float dOuterE = EvalPolylineDistAndParam(p, s_s3OuterSlopeW, true, out float uOuterE);
            float dBranchW = EvalPolylineDistAndParam(p, s_s3BranchSlopeW, false, out float uBranchW);
            float dBranchE = EvalPolylineDistAndParam(p, s_s3BranchSlopeW, true, out float uBranchE);

            float hOuterW = EvalStage3CurveRampHeight(dOuterW, uOuterW, 1.85f, peakH: 1.28f, endH: 0.45f);
            float hOuterE = EvalStage3CurveRampHeight(dOuterE, uOuterE, 1.85f, peakH: 1.28f, endH: 0.45f);
            float hBranchW = EvalStage3CurveRampHeight(dBranchW, uBranchW, 1.58f, peakH: 0.88f, endH: 0.45f);
            float hBranchE = EvalStage3CurveRampHeight(dBranchE, uBranchE, 1.58f, peakH: 0.88f, endH: 0.45f);

            float h = Mathf.Max(hCenter, Mathf.Max(EvalSpawnS3(lx, lz), EvalSpawnS3(-lx, -lz)));
            h = SmoothMax(h, Mathf.Max(hPocketN, hPocketS), 0.14f);
            h = SmoothMax(h, Mathf.Max(hOuterW, hOuterE), 0.16f);
            h = SmoothMax(h, Mathf.Max(hBranchW, hBranchE), 0.16f);
            return h;
        }

        public static float SampleTerrainHeightLocal(float lx, float lz, InkBlitzArenaSettings settings = null)
        {
            if (settings != null && settings.stageId == 3)
            {
                return SampleStage3TerrainHeightLocal(lx, lz, settings.teamAPedestalLocal);
            }
            if (settings != null && settings.stageId == 2)
            {
                Vector3 pedS2 = new Vector3(Mathf.Abs(settings.teamAPedestalLocal.x), settings.teamAPedestalLocal.y, -Mathf.Abs(settings.teamAPedestalLocal.z));
                return SampleStage2TerrainHeightLocal(lx, lz, pedS2);
            }

            Vector3 pedSE = (settings != null) ? settings.teamAPedestalLocal : new Vector3(8.0f, 1.35f, -12.8f);
            Vector3 p = new Vector3(Mathf.Abs(pedSE.x), pedSE.y, -Mathf.Abs(pedSE.z));

            float hCenter = EvalCenterMoundHeight(lx, lz);
            float hSW = EvalSpawnTerraceSW(lx, lz);
            float hNE = EvalSpawnTerraceSW(-lx, -lz);
            float hWingSE = EvalHighGroundWingSE(lx, lz, p);
            float hWingNW = EvalHighGroundWingSE(-lx, -lz, p);

            return Mathf.Max(hCenter, Mathf.Max(Mathf.Max(hSW, hNE), Mathf.Max(hWingSE, hWingNW)));
        }

        public static Vector3 SampleTerrainNormalLocal(float lx, float lz, InkBlitzArenaSettings settings = null)
        {
            const float eps = 0.08f;
            float hx1 = SampleTerrainHeightLocal(lx + eps, lz, settings);
            float hx0 = SampleTerrainHeightLocal(lx - eps, lz, settings);
            float hz1 = SampleTerrainHeightLocal(lx, lz + eps, settings);
            float hz0 = SampleTerrainHeightLocal(lx, lz - eps, settings);
            float dhdx = (hx1 - hx0) / (2f * eps);
            float dhdz = (hz1 - hz0) / (2f * eps);
            return new Vector3(-dhdx, 1f, -dhdz).normalized;
        }

        public static Mesh BuildSmoothTerrainMesh(InkBlitzArenaSettings settings = null)
        {
            InkBlitzArenaSettings cfg = settings ?? new InkBlitzArenaSettings();
            if (cfg.stageId == 3)
                return BuildStage3NonRectTerrainMesh(cfg);
            const int nx = 96;  // 0.25m X cells across 24m
            const int nz = 128; // 0.25m Z cells across 32m
            const float baseBottomY = -0.60f;

            float widthX = cfg.arenaWidthX;
            float lengthZ = cfg.arenaLengthZ;
            float halfW = widthX * 0.5f;
            float halfL = lengthZ * 0.5f;
            float invW = 1f / Mathf.Max(0.01f, widthX);
            float invL = 1f / Mathf.Max(0.01f, lengthZ);

            int topVertCount = (nx + 1) * (nz + 1);
            int skirtVertCount = 2 * ((nx + 1) + (nz + 1)) * 2 + 4;
            var verts = new List<Vector3>(topVertCount + skirtVertCount);
            var norms = new List<Vector3>(topVertCount + skirtVertCount);
            var uvs = new List<Vector2>(topVertCount + skirtVertCount);
            var tris = new List<int>(nx * nz * 6 + 2 * (nx + nz) * 6 + 6);

            for (int iz = 0; iz <= nz; iz++)
            {
                float lz = -halfL + (iz / (float)nz) * lengthZ;
                float v = (lz + halfL) * invL;
                for (int ix = 0; ix <= nx; ix++)
                {
                    float lx = -halfW + (ix / (float)nx) * widthX;
                    float ly = SampleTerrainHeightLocal(lx, lz, cfg);
                    verts.Add(new Vector3(lx, ly, lz));
                    norms.Add(SampleTerrainNormalLocal(lx, lz, cfg));
                    uvs.Add(new Vector2((lx + halfW) * invW, v));
                }
            }

            // 180-deg rotationally invariant triangulation (v00 -> v11 diagonal maps to itself under (x,z)->(-x,-z))
            int stride = nx + 1;
            for (int iz = 0; iz < nz; iz++)
            {
                int row0 = iz * stride;
                int row1 = (iz + 1) * stride;
                for (int ix = 0; ix < nx; ix++)
                {
                    int v00 = row0 + ix;
                    int v10 = row0 + ix + 1;
                    int v01 = row1 + ix;
                    int v11 = row1 + ix + 1;

                    tris.Add(v00);
                    tris.Add(v01);
                    tris.Add(v11);

                    tris.Add(v00);
                    tris.Add(v11);
                    tris.Add(v10);
                }
            }

            // Watertight outer skirt & solid bottom cap
            void AppendSkirtStrip(int count, System.Func<int, Vector3> sampleEdgeTop, Vector3 outwardNormal)
            {
                int baseIdx = verts.Count;
                for (int i = 0; i <= count; i++)
                {
                    Vector3 topPt = sampleEdgeTop(i);
                    Vector2 uv = new Vector2((topPt.x + halfW) * invW, (topPt.z + halfL) * invL);
                    verts.Add(topPt);
                    norms.Add(outwardNormal);
                    uvs.Add(uv);

                    verts.Add(new Vector3(topPt.x, baseBottomY, topPt.z));
                    norms.Add(outwardNormal);
                    uvs.Add(uv);
                }
                for (int i = 0; i < count; i++)
                {
                    int t0 = baseIdx + i * 2;
                    int b0 = t0 + 1;
                    int t1 = baseIdx + (i + 1) * 2;
                    int b1 = t1 + 1;
                    tris.Add(t0); tris.Add(t1); tris.Add(b1);
                    tris.Add(t0); tris.Add(b1); tris.Add(b0);
                }
            }

            AppendSkirtStrip(nx, i => verts[0 * stride + i], Vector3.back);
            AppendSkirtStrip(nz, i => verts[i * stride + nx], Vector3.right);
            AppendSkirtStrip(nx, i => verts[nz * stride + (nx - i)], Vector3.forward);
            AppendSkirtStrip(nz, i => verts[(nz - i) * stride + 0], Vector3.left);

            int botBase = verts.Count;
            verts.Add(new Vector3(-halfW, baseBottomY, -halfL)); norms.Add(Vector3.down); uvs.Add(new Vector2(0f, 0f));
            verts.Add(new Vector3(halfW, baseBottomY, -halfL));  norms.Add(Vector3.down); uvs.Add(new Vector2(1f, 0f));
            verts.Add(new Vector3(halfW, baseBottomY, halfL));   norms.Add(Vector3.down); uvs.Add(new Vector2(1f, 1f));
            verts.Add(new Vector3(-halfW, baseBottomY, halfL));  norms.Add(Vector3.down); uvs.Add(new Vector2(0f, 1f));
            tris.Add(botBase + 0); tris.Add(botBase + 1); tris.Add(botBase + 2);
            tris.Add(botBase + 0); tris.Add(botBase + 2); tris.Add(botBase + 3);

            var mesh = new Mesh
            {
                name = "ArenaTerrainManifold_ArenaPlanarUV"
            };
            mesh.SetVertices(verts);
            mesh.SetNormals(norms);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(tris, 0);
            mesh.RecalculateBounds();
            return mesh;
        }

        public static Vector2 EvalStage3SdfGrad(float lx, float lz)
        {
            const float eps = 0.06f;
            float gx = (EvalStage3PlayableSdf(lx + eps, lz) - EvalStage3PlayableSdf(lx - eps, lz)) / (2f * eps);
            float gz = (EvalStage3PlayableSdf(lx, lz + eps) - EvalStage3PlayableSdf(lx, lz - eps)) / (2f * eps);
            Vector2 g = new Vector2(gx, gz);
            float mag = g.magnitude;
            return (mag > 1e-5f) ? (g / mag) : Vector2.right;
        }

        public static Mesh BuildStage3NonRectTerrainMesh(InkBlitzArenaSettings cfg)
        {
            const int nx = 144; // 0.25m X cells across 36m
            const int nz = 216; // 0.25m Z cells across 54m
            float widthX = cfg.arenaWidthX;
            float lengthZ = cfg.arenaLengthZ;
            float halfW = widthX * 0.5f;
            float halfL = lengthZ * 0.5f;
            float invW = 1f / Mathf.Max(0.01f, widthX);
            float invL = 1f / Mathf.Max(0.01f, lengthZ);

            int stride = nx + 1;
            int totalGrid = (nx + 1) * (nz + 1);
            float[] sdfGrid = new float[totalGrid];
            int[] vertMap = new int[totalGrid];
            for (int i = 0; i < totalGrid; i++) vertMap[i] = -1;

            for (int iz = 0; iz <= nz; iz++)
            {
                float lz = -halfL + (iz / (float)nz) * lengthZ;
                int row = iz * stride;
                for (int ix = 0; ix <= nx; ix++)
                {
                    float lx = -halfW + (ix / (float)nx) * widthX;
                    sdfGrid[row + ix] = EvalStage3PlayableSdf(lx, lz);
                }
            }

            var verts = new List<Vector3>(18000);
            var norms = new List<Vector3>(18000);
            var uvs = new List<Vector2>(18000);
            var tris = new List<int>(90000);

            int GetOrAddVertex(int ix, int iz)
            {
                int idx = iz * stride + ix;
                if (vertMap[idx] >= 0) return vertMap[idx];

                float lx = -halfW + (ix / (float)nx) * widthX;
                float lz = -halfL + (iz / (float)nz) * lengthZ;
                float d = sdfGrid[idx];
                // Snap slightly-outside boundary vertices cleanly under the perimeter wall (sdf = +0.24m) for watertight overlap
                if (d > 0.24f)
                {
                    Vector2 g = EvalStage3SdfGrad(lx, lz);
                    float pull = Mathf.Min(d - 0.24f, 0.45f);
                    lx -= g.x * pull;
                    lz -= g.y * pull;
                }
                float ly = SampleTerrainHeightLocal(lx, lz, cfg);
                int vi = verts.Count;
                verts.Add(new Vector3(lx, ly, lz));
                norms.Add(SampleTerrainNormalLocal(lx, lz, cfg));
                uvs.Add(new Vector2((lx + halfW) * invW, (lz + halfL) * invL));
                vertMap[idx] = vi;
                return vi;
            }

            for (int iz = 0; iz < nz; iz++)
            {
                int row0 = iz * stride;
                int row1 = (iz + 1) * stride;
                for (int ix = 0; ix < nx; ix++)
                {
                    float d00 = sdfGrid[row0 + ix];
                    float d10 = sdfGrid[row0 + ix + 1];
                    float d01 = sdfGrid[row1 + ix];
                    float d11 = sdfGrid[row1 + ix + 1];
                    if (d00 > 0.18f && d10 > 0.18f && d01 > 0.18f && d11 > 0.18f)
                        continue;

                    int v00 = GetOrAddVertex(ix, iz);
                    int v10 = GetOrAddVertex(ix + 1, iz);
                    int v01 = GetOrAddVertex(ix, iz + 1);
                    int v11 = GetOrAddVertex(ix + 1, iz + 1);

                    tris.Add(v00); tris.Add(v01); tris.Add(v11);
                    tris.Add(v00); tris.Add(v11); tris.Add(v10);
                }
            }

            var mesh = new Mesh
            {
                name = "ArenaTerrainManifold_Stage3_CurvedPocketSlope",
                indexFormat = UnityEngine.Rendering.IndexFormat.UInt32
            };
            mesh.SetVertices(verts);
            mesh.SetNormals(norms);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(tris, 0);
            mesh.RecalculateBounds();
            return mesh;
        }

        public static Mesh BuildStage3PerimeterWallMesh(InkBlitzArenaSettings cfg)
        {
            // Marching Squares zero-contour extraction (sdf == 0) -> watertight solid foundation skirt + curved perimeter guard wall!
            // Zero floating geometry: outer wall extends solidly from wall crest all the way down to baseBottomY (-1.45m).
            const int nx = 144;
            const int nz = 216;
            const float wallThickness = 0.38f;
            const float baseBottomY = -1.45f;

            float widthX = cfg.arenaWidthX;
            float lengthZ = cfg.arenaLengthZ;
            float halfW = widthX * 0.5f;
            float halfL = lengthZ * 0.5f;
            float dx = widthX / nx;
            float dz = lengthZ / nz;

            int stride = nx + 1;
            float[] sdf = new float[(nx + 1) * (nz + 1)];
            for (int iz = 0; iz <= nz; iz++)
            {
                float lz = -halfL + iz * dz;
                int row = iz * stride;
                for (int ix = 0; ix <= nx; ix++)
                {
                    float lx = -halfW + ix * dx;
                    sdf[row + ix] = EvalStage3PlayableSdf(lx, lz);
                }
            }

            var verts = new List<Vector3>(32000);
            var norms = new List<Vector3>(32000);
            var uvs = new List<Vector2>(32000);
            var tris = new List<int>(48000);

            Vector2 LerpEdge(Vector2 a, Vector2 b, float va, float vb)
            {
                float denom = va - vb;
                float t = (Mathf.Abs(denom) > 1e-6f) ? Mathf.Clamp01(va / denom) : 0.5f;
                return Vector2.Lerp(a, b, t);
            }

            void AddWallSegment(Vector2 a, Vector2 b)
            {
                Vector2 seg = b - a;
                float segLen = seg.magnitude;
                if (segLen < 1e-4f) return;

                // Orient segment so stage interior (sdf < 0) is on LEFT and exterior (sdf > 0) is on RIGHT
                // In Unity XZ plane, right-hand normal of (sx, sz) is (sz, -sx)
                Vector2 mid = (a + b) * 0.5f;
                Vector2 gradMid = EvalStage3SdfGrad(mid.x, mid.y);
                Vector2 rightN = new Vector2(seg.y, -seg.x) / segLen;
                if (Vector2.Dot(rightN, gradMid) < 0f)
                {
                    Vector2 tmp = a; a = b; b = tmp;
                    rightN = -rightN;
                }

                Vector2 out0 = EvalStage3SdfGrad(a.x, a.y);
                Vector2 out1 = EvalStage3SdfGrad(b.x, b.y);

                float EvalLocalWallHeight(Vector2 pt)
                {
                    // Lower, scenic guard parapet (0.95m) along elevated outer curved slopes so slope elevation reads clearly,
                    // taller tactical walls (1.90m) around central arena & hooked pockets.
                    float tSlopeX = SmoothStep01((Mathf.Abs(pt.x) - 10.2f) / 2.2f);
                    float tSlopeZ = SmoothStep01((Mathf.Abs(pt.y) - 22.0f) / 1.8f);
                    float slopeFactor = Mathf.Max(tSlopeX, tSlopeZ);
                    return Mathf.Lerp(1.90f, 0.95f, slopeFactor);
                }

                float y0 = SampleTerrainHeightLocal(a.x, a.y, cfg);
                float y1 = SampleTerrainHeightLocal(b.x, b.y, cfg);
                float top0 = y0 + EvalLocalWallHeight(a);
                float top1 = y1 + EvalLocalWallHeight(b);
                float inBot0 = y0 - 0.35f;
                float inBot1 = y1 - 0.35f;

                Vector2 aOut = a + out0 * wallThickness;
                Vector2 bOut = b + out1 * wallThickness;

                Vector3 inN = new Vector3(-rightN.x, 0f, -rightN.y);
                Vector3 exN = new Vector3(rightN.x, 0f, rightN.y);

                void PushQuad(Vector3 q0, Vector3 q1, Vector3 q2, Vector3 q3, Vector3 nrm)
                {
                    int bi = verts.Count;
                    verts.Add(q0); verts.Add(q1); verts.Add(q2); verts.Add(q3);
                    norms.Add(nrm); norms.Add(nrm); norms.Add(nrm); norms.Add(nrm);
                    uvs.Add(new Vector2(0f, 0f)); uvs.Add(new Vector2(1f, 0f));
                    uvs.Add(new Vector2(1f, 1f)); uvs.Add(new Vector2(0f, 1f));
                    tris.Add(bi); tris.Add(bi + 1); tris.Add(bi + 2);
                    tris.Add(bi); tris.Add(bi + 2); tris.Add(bi + 3);
                }

                // 1. Inner face (facing -rightN into playable arena/slope)
                PushQuad(
                    new Vector3(a.x, inBot0, a.y),
                    new Vector3(b.x, inBot1, b.y),
                    new Vector3(b.x, top1,   b.y),
                    new Vector3(a.x, top0,   a.y),
                    inN);

                // 2. Top cap (facing +Y)
                PushQuad(
                    new Vector3(a.x,    top0, a.y),
                    new Vector3(b.x,    top1, b.y),
                    new Vector3(bOut.x, top1, bOut.y),
                    new Vector3(aOut.x, top0, aOut.y),
                    Vector3.up);

                // 3. Outer solid wall + grounded foundation skirt (from top crest all the way down to baseBottomY = -1.35m)
                PushQuad(
                    new Vector3(aOut.x, baseBottomY, aOut.y),
                    new Vector3(aOut.x, top0,        aOut.y),
                    new Vector3(bOut.x, top1,        bOut.y),
                    new Vector3(bOut.x, baseBottomY, bOut.y),
                    exN);
            }

            for (int iz = 0; iz < nz; iz++)
            {
                float z0 = -halfL + iz * dz;
                float z1 = z0 + dz;
                int row0 = iz * stride;
                int row1 = (iz + 1) * stride;
                for (int ix = 0; ix < nx; ix++)
                {
                    float x0 = -halfW + ix * dx;
                    float x1 = x0 + dx;

                    float v0 = sdf[row0 + ix];       // BL (x0, z0)
                    float v1 = sdf[row0 + ix + 1];   // BR (x1, z0)
                    float v2 = sdf[row1 + ix + 1];   // TR (x1, z1)
                    float v3 = sdf[row1 + ix];       // TL (x0, z1)

                    int mask = (v0 < 0f ? 1 : 0) | (v1 < 0f ? 2 : 0) | (v2 < 0f ? 4 : 0) | (v3 < 0f ? 8 : 0);
                    if (mask == 0 || mask == 15) continue;

                    Vector2 pBL = new Vector2(x0, z0);
                    Vector2 pBR = new Vector2(x1, z0);
                    Vector2 pTR = new Vector2(x1, z1);
                    Vector2 pTL = new Vector2(x0, z1);

                    Vector2 eB = LerpEdge(pBL, pBR, v0, v1); // bottom edge (0-1)
                    Vector2 eR = LerpEdge(pBR, pTR, v1, v2); // right edge  (1-2)
                    Vector2 eT = LerpEdge(pTR, pTL, v2, v3); // top edge    (2-3)
                    Vector2 eL = LerpEdge(pTL, pBL, v3, v0); // left edge   (3-0)

                    switch (mask)
                    {
                        case 1:  AddWallSegment(eL, eB); break;
                        case 2:  AddWallSegment(eB, eR); break;
                        case 3:  AddWallSegment(eL, eR); break;
                        case 4:  AddWallSegment(eR, eT); break;
                        case 5:
                            if (EvalStage3PlayableSdf((x0 + x1) * 0.5f, (z0 + z1) * 0.5f) < 0f)
                            { AddWallSegment(eL, eT); AddWallSegment(eB, eR); }
                            else
                            { AddWallSegment(eL, eB); AddWallSegment(eR, eT); }
                            break;
                        case 6:  AddWallSegment(eB, eT); break;
                        case 7:  AddWallSegment(eL, eT); break;
                        case 8:  AddWallSegment(eT, eL); break;
                        case 9:  AddWallSegment(eT, eB); break;
                        case 10:
                            if (EvalStage3PlayableSdf((x0 + x1) * 0.5f, (z0 + z1) * 0.5f) < 0f)
                            { AddWallSegment(eT, eR); AddWallSegment(eB, eL); }
                            else
                            { AddWallSegment(eB, eR); AddWallSegment(eT, eL); }
                            break;
                        case 11: AddWallSegment(eT, eR); break;
                        case 12: AddWallSegment(eR, eL); break;
                        case 13: AddWallSegment(eR, eB); break;
                        case 14: AddWallSegment(eB, eL); break;
                    }
                }
            }

            var mesh = new Mesh
            {
                name = "Stage3_CurvedPerimeterWallMesh",
                indexFormat = UnityEngine.Rendering.IndexFormat.UInt32
            };
            mesh.SetVertices(verts);
            mesh.SetNormals(norms);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(tris, 0);
            mesh.RecalculateBounds();
            return mesh;
        }

        private static Mesh GetOrCreateOvalIslandMesh()
        {
            if (s_cachedRuntimeOvalIslandMesh != null)
                return s_cachedRuntimeOvalIslandMesh;

            const int segs = 28;
            const float rx = 1.95f;
            const float rz = 1.12f;
            const float h = 2.20f;
            const float yBot = -0.35f;

            var verts = new List<Vector3>();
            var norms = new List<Vector3>();
            var uvs = new List<Vector2>();
            var tris = new List<int>();

            // Side ring
            int sideBase = 0;
            for (int i = 0; i <= segs; i++)
            {
                float ang = (i / (float)segs) * Mathf.PI * 2f;
                float cx = Mathf.Cos(ang);
                float sz = Mathf.Sin(ang);
                float px = cx * rx;
                float pz = sz * rz;
                Vector3 nrm = new Vector3(cx / rx, 0f, sz / rz).normalized;

                verts.Add(new Vector3(px, yBot, pz));
                norms.Add(nrm);
                uvs.Add(new Vector2(i / (float)segs, 0f));

                verts.Add(new Vector3(px, h, pz));
                norms.Add(nrm);
                uvs.Add(new Vector2(i / (float)segs, 1f));
            }
            for (int i = 0; i < segs; i++)
            {
                int b0 = sideBase + i * 2;
                int t0 = b0 + 1;
                int b1 = b0 + 2;
                int t1 = b0 + 3;
                // Outward-facing CW winding for CCW angle sweep viewed from outside in Unity left-handed XZ plane
                tris.Add(b0); tris.Add(t0); tris.Add(t1);
                tris.Add(b0); tris.Add(t1); tris.Add(b1);
            }

            // Top cap
            int topCenter = verts.Count;
            verts.Add(new Vector3(0f, h, 0f));
            norms.Add(Vector3.up);
            uvs.Add(new Vector2(0.5f, 0.5f));
            int topRingBase = verts.Count;
            for (int i = 0; i <= segs; i++)
            {
                float ang = (i / (float)segs) * Mathf.PI * 2f;
                verts.Add(new Vector3(Mathf.Cos(ang) * rx, h, Mathf.Sin(ang) * rz));
                norms.Add(Vector3.up);
                uvs.Add(new Vector2(0.5f + 0.5f * Mathf.Cos(ang), 0.5f + 0.5f * Mathf.Sin(ang)));
            }
            for (int i = 0; i < segs; i++)
            {
                tris.Add(topCenter);
                tris.Add(topRingBase + i + 1);
                tris.Add(topRingBase + i);
            }

            s_cachedRuntimeOvalIslandMesh = new Mesh { name = "Stage3_OvalPocketIslandMesh" };
            s_cachedRuntimeOvalIslandMesh.SetVertices(verts);
            s_cachedRuntimeOvalIslandMesh.SetNormals(norms);
            s_cachedRuntimeOvalIslandMesh.SetUVs(0, uvs);
            s_cachedRuntimeOvalIslandMesh.SetTriangles(tris, 0);
            s_cachedRuntimeOvalIslandMesh.RecalculateBounds();
            return s_cachedRuntimeOvalIslandMesh;
        }

        private void CreateOvalIslandObstacle(Transform parent, string objName, int arenaIndex, int landmarkId, Vector3 localPos, float yawDeg)
        {
            var go = new GameObject(objName);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
            go.transform.localRotation = Quaternion.Euler(0f, yawDeg, 0f);
            go.transform.localScale = Vector3.one;

            Mesh ovalMesh = GetOrCreateOvalIslandMesh();
            var mf = go.AddComponent<MeshFilter>();
            mf.sharedMesh = ovalMesh;
            var mr = go.AddComponent<MeshRenderer>();
            mr.sharedMaterial = coverMaterial ?? wallMaterial ?? GetFallbackCoverMaterial();

            var mc = go.AddComponent<MeshCollider>();
            mc.sharedMesh = ovalMesh;
            mc.convex = true;

            // Separate child BoxCollider (no MeshRenderer) so TurfGridSystem masks the island footprint
            // WITHOUT ObstacleWallFluidSystem overwriting the smooth oval pillar MeshFilter with a 1x1x1 cube!
            var maskChild = new GameObject("TurfMaskCollider");
            maskChild.transform.SetParent(go.transform, false);
            maskChild.transform.localPosition = Vector3.zero;
            maskChild.transform.localRotation = Quaternion.identity;
            maskChild.transform.localScale = Vector3.one;
            var bc = maskChild.AddComponent<BoxCollider>();
            bc.center = new Vector3(0f, 1.00f, 0f);
            bc.size = new Vector3(2.75f, 2.15f, 1.55f);

            var tag = go.AddComponent<UniversalSemanticEntityTag>();
            tag.entityId = landmarkId;
            tag.arenaIndex = arenaIndex;
            tag.teamId = 0;
            tag.baseKind = UniversalEntityKind.CoverOrFriendlyRefuge;
            tag.boundingRadius = 1.65f;
        }

        public static Mesh BuildBeveledPedestalMesh()
        {
            // Flush chamfered low-profile Goal Pad (outer 1.88m -> inner 1.32m over 0.055m rise => ~11-deg bevel, zero step!)
            const float outerHalf = 0.94f;
            const float innerHalf = 0.66f;
            const float botY = -0.04f;
            const float topY = 0.055f;

            Vector3[] v =
            {
                // Top quad (0..3)
                new Vector3(-innerHalf, topY, -innerHalf),
                new Vector3(-innerHalf, topY,  innerHalf),
                new Vector3( innerHalf, topY,  innerHalf),
                new Vector3( innerHalf, topY, -innerHalf),
                // South bevel (4..7)
                new Vector3(-outerHalf, botY, -outerHalf),
                new Vector3(-innerHalf, topY, -innerHalf),
                new Vector3( innerHalf, topY, -innerHalf),
                new Vector3( outerHalf, botY, -outerHalf),
                // East bevel (8..11)
                new Vector3( outerHalf, botY, -outerHalf),
                new Vector3( innerHalf, topY, -innerHalf),
                new Vector3( innerHalf, topY,  innerHalf),
                new Vector3( outerHalf, botY,  outerHalf),
                // North bevel (12..15)
                new Vector3( outerHalf, botY,  outerHalf),
                new Vector3( innerHalf, topY,  innerHalf),
                new Vector3(-innerHalf, topY,  innerHalf),
                new Vector3(-outerHalf, botY,  outerHalf),
                // West bevel (16..19)
                new Vector3(-outerHalf, botY,  outerHalf),
                new Vector3(-innerHalf, topY,  innerHalf),
                new Vector3(-innerHalf, topY, -innerHalf),
                new Vector3(-outerHalf, botY, -outerHalf),
            };

            int[] tris = new int[5 * 6];
            for (int f = 0; f < 5; f++)
            {
                int b = f * 4;
                tris[f * 6 + 0] = b + 0;
                tris[f * 6 + 1] = b + 1;
                tris[f * 6 + 2] = b + 2;
                tris[f * 6 + 3] = b + 0;
                tris[f * 6 + 4] = b + 2;
                tris[f * 6 + 5] = b + 3;
            }

            var mesh = new Mesh { name = "GoalPedestalBevelMesh" };
            mesh.vertices = v;
            mesh.triangles = tris;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            return mesh;
        }

        private Mesh GetOrCreateTerrainMesh(InkBlitzArenaSettings cfg)
        {
            int stId = (cfg != null) ? cfg.stageId : 1;
            if (stId == 3)
            {
                if (s_cachedRuntimeTerrainMeshStage3 == null)
                {
                    s_cachedRuntimeTerrainMeshStage3 = BuildSmoothTerrainMesh(cfg);
                    s_cachedRuntimeTerrainMeshStage3.name = "ArenaTerrainManifold_Stage3_PocketSlope";
                }
                return s_cachedRuntimeTerrainMeshStage3;
            }
            if (stId == 2)
            {
                if (s_cachedRuntimeTerrainMeshStage2 == null)
                {
                    s_cachedRuntimeTerrainMeshStage2 = BuildSmoothTerrainMesh(cfg);
                    s_cachedRuntimeTerrainMeshStage2.name = "ArenaTerrainManifold_Stage2_TwinFlank";
                }
                return s_cachedRuntimeTerrainMeshStage2;
            }
            if (sharedTerrainMeshAsset != null)
                return sharedTerrainMeshAsset;
            if (s_cachedRuntimeTerrainMesh == null)
                s_cachedRuntimeTerrainMesh = BuildSmoothTerrainMesh(cfg);
            return s_cachedRuntimeTerrainMesh;
        }

        private Mesh GetOrCreatePedestalMesh()
        {
            if (sharedPedestalBevelMeshAsset != null)
                return sharedPedestalBevelMeshAsset;
            if (s_cachedRuntimePedestalMesh == null)
                s_cachedRuntimePedestalMesh = BuildBeveledPedestalMesh();
            return s_cachedRuntimePedestalMesh;
        }

        public void EnsureTerrainManifoldReady(InkBlitzArenaSettings settings = null)
        {
            Transform floorsRoot = transform.Find("WalkableFloors");
            if (floorsRoot == null) return;

            Transform manifold = floorsRoot.Find("ArenaTerrainManifold");
            if (manifold == null) return;

            Mesh terrainMesh = GetOrCreateTerrainMesh(settings);
            var mf = manifold.GetComponent<MeshFilter>();
            if (mf != null && mf.sharedMesh == null)
                mf.sharedMesh = terrainMesh;
            var mc = manifold.GetComponent<MeshCollider>();
            if (mc != null && mc.sharedMesh == null)
                mc.sharedMesh = terrainMesh;

            Transform landmarks = transform.Find("Landmarks");
            if (landmarks != null)
            {
                Mesh pedMesh = GetOrCreatePedestalMesh();
                string[] peds = { "Pedestal_TeamA/BaseStep", "Pedestal_TeamB/BaseStep" };
                for (int i = 0; i < peds.Length; i++)
                {
                    Transform bs = landmarks.Find(peds[i]);
                    if (bs == null) continue;
                    var pmf = bs.GetComponent<MeshFilter>();
                    if (pmf != null && pmf.sharedMesh == null)
                        pmf.sharedMesh = pedMesh;
                }
            }
        }

        public void BuildStage(int arenaIndex, InkBlitzArenaSettings settings)
        {
            ClearExistingChildren();
            paintableFloorRenderers.Clear();

            InkBlitzArenaSettings cfg = settings ?? new InkBlitzArenaSettings();
            Vector3 pedA = cfg.teamAPedestalLocal; // (+8.0, 1.35, -12.8) SE Goal Citadel Summit
            Vector3 pedB = cfg.teamBPedestalLocal; // (-8.0, 1.35, +12.8) NW Goal Citadel Summit

            // 1. Unified C1-Smooth 180-deg Symmetric Walkable Terrain Manifold (Zero cliffs, stairs, lips, or wall trenches!)
            GameObject floorsRoot = CreateChildFolder("WalkableFloors");
            CreatePaintableTerrainManifold(floorsRoot.transform, "ArenaTerrainManifold", cfg);

            // Preserve symmetric high-ground spatial anchors for stage inspection & self-tests
            CreateSpatialAnchor(floorsRoot.transform, "Overlook_SE", new Vector3(9.6f, 0.675f, -2.0f));
            CreateSpatialAnchor(floorsRoot.transform, "Overlook_NW", new Vector3(-9.6f, 0.675f, 2.0f));

            // 2. Perimeter Walls & Ground-Seated Tactical Covers (Unpaintable)
            GameObject wallsRoot = CreateChildFolder("WallsAndCovers");
            float wallH = 3.4f;
            float wallT = 0.8f;
            float halfW = cfg.arenaWidthX * 0.5f;
            float halfL = cfg.arenaLengthZ * 0.5f;

            if (cfg.stageId != 3)
            {
                CreateStaticWall(wallsRoot.transform, "Wall_North",
                    new Vector3(0f, wallH * 0.5f, halfL + wallT * 0.5f), new Vector3(cfg.arenaWidthX + wallT * 2f, wallH, wallT));
                CreateStaticWall(wallsRoot.transform, "Wall_South",
                    new Vector3(0f, wallH * 0.5f, -halfL - wallT * 0.5f), new Vector3(cfg.arenaWidthX + wallT * 2f, wallH, wallT));
                CreateStaticWall(wallsRoot.transform, "Wall_East",
                    new Vector3(halfW + wallT * 0.5f, wallH * 0.5f, 0f), new Vector3(wallT, wallH, cfg.arenaLengthZ));
                CreateStaticWall(wallsRoot.transform, "Wall_West",
                    new Vector3(-halfW - wallT * 0.5f, wallH * 0.5f, 0f), new Vector3(wallT, wallH, cfg.arenaLengthZ));

                // Overlook sniper screens & Mid-SkyBridge cover parapets (Stage 1 & 2)
                CreateStaticWall(wallsRoot.transform, "Pillar_Overlook_SE",
                    new Vector3(8.55f, 1.125f, -1.2f), new Vector3(0.52f, 2.25f, 1.15f));
                CreateStaticWall(wallsRoot.transform, "Pillar_Overlook_NW",
                    new Vector3(-8.55f, 1.125f, 1.2f), new Vector3(0.52f, 2.25f, 1.15f));

                CreateStaticWall(wallsRoot.transform, "Parapet_SkyBridge_SE",
                    new Vector3(9.40f, 0.95f, -7.2f), new Vector3(0.46f, 1.90f, 1.25f));
                CreateStaticWall(wallsRoot.transform, "Parapet_SkyBridge_NW",
                    new Vector3(-9.40f, 0.95f, 7.2f), new Vector3(0.46f, 1.90f, 1.25f));
            }

            if (cfg.stageId == 3)
            {
                // Stage 3: Organic Non-Rectangular Curved Hook Pockets + Grounded Curved Embankment Slopes (180-deg Symmetric)
                // 1. Continuous curved perimeter wall + solid grounded foundation skirt (zero floating geometry!)
                if (s_cachedRuntimeWallMeshStage3 == null)
                    s_cachedRuntimeWallMeshStage3 = BuildStage3PerimeterWallMesh(cfg);

                var perimGo = new GameObject("Wall_Stage3_Perimeter");
                perimGo.transform.SetParent(wallsRoot.transform, false);
                perimGo.transform.localPosition = Vector3.zero;
                perimGo.transform.localRotation = Quaternion.identity;
                perimGo.transform.localScale = Vector3.one;
                var pmf = perimGo.AddComponent<MeshFilter>();
                pmf.sharedMesh = s_cachedRuntimeWallMeshStage3;
                var pmr = perimGo.AddComponent<MeshRenderer>();
                pmr.sharedMaterial = wallMaterial ?? GetFallbackWallMaterial();
                var pmc = perimGo.AddComponent<MeshCollider>();
                pmc.convex = false;
                pmc.sharedMesh = s_cachedRuntimeWallMeshStage3;

                // 2. Smooth Oval Island Pillars centered inside North & South Hooked Goal Pockets (~2.5m dual clearances on both sides)
                float islNY = SampleTerrainHeightLocal(-0.8f, 19.1f, cfg);
                float islSY = SampleTerrainHeightLocal(0.8f, -19.1f, cfg);
                CreateOvalIslandObstacle(wallsRoot.transform, "PocketIsland_N", arenaIndex, 22,
                    new Vector3(-0.8f, islNY, 19.1f), 6f);
                CreateOvalIslandObstacle(wallsRoot.transform, "PocketIsland_S", arenaIndex, 23,
                    new Vector3(0.8f, islSY, -19.1f), 186f);

                // 3. Familiar Box Tactical Covers inside the Elongated Rectangular Central Arena (180-deg Symmetric)
                CreateCoverBlock(wallsRoot.transform, "Cover_CenterSE", arenaIndex, 10,
                    new Vector3(3.90f, 0.85f, -0.80f), new Vector3(1.75f, 1.70f, 1.30f), 18f);
                CreateCoverBlock(wallsRoot.transform, "Cover_CenterNW", arenaIndex, 11,
                    new Vector3(-3.90f, 0.85f, 0.80f), new Vector3(1.75f, 1.70f, 1.30f), 198f);

                CreateCoverBlock(wallsRoot.transform, "Cover_ArenaMidSW", arenaIndex, 12,
                    new Vector3(-3.60f, 0.85f, -5.20f), new Vector3(1.90f, 1.70f, 1.25f), -16f);
                CreateCoverBlock(wallsRoot.transform, "Cover_ArenaMidNE", arenaIndex, 13,
                    new Vector3(3.60f, 0.85f, 5.20f), new Vector3(1.90f, 1.70f, 1.25f), 164f);

                CreateCoverBlock(wallsRoot.transform, "Cover_ArenaMidSE", arenaIndex, 14,
                    new Vector3(4.40f, 0.85f, -5.40f), new Vector3(1.80f, 1.70f, 1.20f), 20f);
                CreateCoverBlock(wallsRoot.transform, "Cover_ArenaMidNW", arenaIndex, 15,
                    new Vector3(-4.40f, 0.85f, 5.40f), new Vector3(1.80f, 1.70f, 1.20f), 200f);

                CreateCoverBlock(wallsRoot.transform, "Cover_FrontGuardS", arenaIndex, 16,
                    new Vector3(-1.20f, 0.85f, -8.80f), new Vector3(2.00f, 1.70f, 1.15f), -12f);
                CreateCoverBlock(wallsRoot.transform, "Cover_FrontGuardN", arenaIndex, 17,
                    new Vector3(1.20f, 0.85f, 8.80f), new Vector3(2.00f, 1.70f, 1.15f), 168f);
            }
            else if (cfg.stageId == 2)
            {
                // Stage 2: Central Sightline-Blocking S-Baffle Chicane + Twin-Flank Choke Covers (180-deg Symmetric)
                CreateCoverBlock(wallsRoot.transform, "Baffle_Central_S", arenaIndex, 20,
                    new Vector3(1.15f, 1.25f, -3.55f), new Vector3(5.60f, 2.50f, 1.10f), 14f);
                CreateCoverBlock(wallsRoot.transform, "Baffle_Central_N", arenaIndex, 21,
                    new Vector3(-1.15f, 1.25f, 3.55f), new Vector3(5.60f, 2.50f, 1.10f), 194f);

                CreateCoverBlock(wallsRoot.transform, "Cover_CenterSE", arenaIndex, 10,
                    new Vector3(4.65f, 0.90f, -0.4f), new Vector3(1.55f, 1.80f, 1.35f), 24f);
                CreateCoverBlock(wallsRoot.transform, "Cover_CenterNW", arenaIndex, 11,
                    new Vector3(-4.65f, 0.90f, 0.4f), new Vector3(1.55f, 1.80f, 1.35f), 204f);

                CreateCoverBlock(wallsRoot.transform, "Cover_FlankGate_SW", arenaIndex, 12,
                    new Vector3(-6.15f, 0.90f, -1.85f), new Vector3(1.85f, 1.80f, 1.25f), -20f);
                CreateCoverBlock(wallsRoot.transform, "Cover_FlankGate_NE", arenaIndex, 13,
                    new Vector3(6.15f, 0.90f, 1.85f), new Vector3(1.85f, 1.80f, 1.25f), 160f);

                CreateCoverBlock(wallsRoot.transform, "Cover_FlankMid_W", arenaIndex, 14,
                    new Vector3(-6.80f, 0.85f, 4.40f), new Vector3(1.75f, 1.70f, 1.25f), 16f);
                CreateCoverBlock(wallsRoot.transform, "Cover_FlankMid_E", arenaIndex, 15,
                    new Vector3(6.80f, 0.85f, -4.40f), new Vector3(1.75f, 1.70f, 1.25f), 196f);

                CreateCoverBlock(wallsRoot.transform, "Cover_CitadelScreen_SE", arenaIndex, 16,
                    new Vector3(3.00f, 0.90f, -8.80f), new Vector3(2.35f, 1.80f, 1.15f), 20f);
                CreateCoverBlock(wallsRoot.transform, "Cover_CitadelScreen_NW", arenaIndex, 17,
                    new Vector3(-3.00f, 0.90f, 8.80f), new Vector3(2.35f, 1.80f, 1.15f), 200f);
            }
            else
            {
                // Stage 1: 8 Symmetric Tactical Valley Cover Blocks (static EKF-SLAM landmarks + ambush/refuge cover)
                CreateCoverBlock(wallsRoot.transform, "Cover_CenterSE", arenaIndex, 10,
                    new Vector3(4.0f, 0.85f, -0.2f), new Vector3(1.7f, 1.70f, 1.3f), 20f);
                CreateCoverBlock(wallsRoot.transform, "Cover_CenterNW", arenaIndex, 11,
                    new Vector3(-4.0f, 0.85f, 0.2f), new Vector3(1.7f, 1.70f, 1.3f), 200f);

                CreateCoverBlock(wallsRoot.transform, "Cover_ValleySW", arenaIndex, 12,
                    new Vector3(-3.2f, 0.85f, -5.8f), new Vector3(2.0f, 1.70f, 1.25f), -18f);
                CreateCoverBlock(wallsRoot.transform, "Cover_ValleyNE", arenaIndex, 13,
                    new Vector3(3.2f, 0.85f, 5.8f), new Vector3(2.0f, 1.70f, 1.25f), 162f);

                CreateCoverBlock(wallsRoot.transform, "Cover_CitadelGate_SE", arenaIndex, 14,
                    new Vector3(2.6f, 0.85f, -7.8f), new Vector3(2.1f, 1.70f, 1.15f), 22f);
                CreateCoverBlock(wallsRoot.transform, "Cover_CitadelGate_NW", arenaIndex, 15,
                    new Vector3(-2.6f, 0.85f, 7.8f), new Vector3(2.1f, 1.70f, 1.15f), 202f);

                CreateCoverBlock(wallsRoot.transform, "Cover_BackMid_S", arenaIndex, 16,
                    new Vector3(-1.2f, 0.80f, -9.6f), new Vector3(1.8f, 1.60f, 1.2f), -12f);
                CreateCoverBlock(wallsRoot.transform, "Cover_BackMid_N", arenaIndex, 17,
                    new Vector3(1.2f, 0.80f, 9.6f), new Vector3(1.8f, 1.60f, 1.2f), 168f);
            }

            // 3. Flush Beveled Goal Pedestal Crowns & Central BlitzCore
            GameObject landmarksRoot = CreateChildFolder("Landmarks");
            float pedAY = SampleTerrainHeightLocal(pedA.x, pedA.z, cfg);
            float pedBY = SampleTerrainHeightLocal(pedB.x, pedB.z, cfg);
            CreatePedestal(landmarksRoot.transform, "Pedestal_TeamA", arenaIndex, 101, 1,
                new Vector3(pedA.x, pedAY, pedA.z), teamAPedestalMaterial, cfg.teamAColor);
            CreatePedestal(landmarksRoot.transform, "Pedestal_TeamB", arenaIndex, 102, -1,
                new Vector3(pedB.x, pedBY, pedB.z), teamBPedestalMaterial, cfg.teamBColor);

            float centerGroundY = SampleTerrainHeightLocal(0f, 0f, cfg);
            CreateBlitzCoreObjective(landmarksRoot.transform, "BlitzCoreObjective", arenaIndex, 100,
                new Vector3(0f, centerGroundY + 0.65f, 0f));

            // 4. 180-deg Symmetric Wall-Side Sky-Bridge 3D Counter-Tennis / Deflect Orbs (`ResourceOrPickup`, tag = +2.0)
            CreateDeflectPowerOrb(landmarksRoot.transform, "DeflectOrb_SkyBridge_SE", arenaIndex, 110, cfg.deflectOrbSELocal, cfg);
            CreateDeflectPowerOrb(landmarksRoot.transform, "DeflectOrb_SkyBridge_NW", arenaIndex, 111, cfg.deflectOrbNWLocal, cfg);
        }

        private GameObject CreateChildFolder(string folderName)
        {
            var go = new GameObject(folderName);
            go.transform.SetParent(transform, false);
            return go;
        }

        private static void CreateSpatialAnchor(Transform parent, string name, Vector3 localPos)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
        }

        private void ClearExistingChildren()
        {
            string[] folders = { "WalkableFloors", "WallsAndCovers", "Landmarks" };
            foreach (string f in folders)
            {
                Transform existing = transform.Find(f);
                if (existing != null)
                {
                    if (Application.isPlaying)
                    {
                        existing.SetParent(null, false);
                        existing.gameObject.SetActive(false);
                        Destroy(existing.gameObject);
                    }
                    else
                    {
                        DestroyImmediate(existing.gameObject);
                    }
                }
            }
        }

        private void CreatePaintableTerrainManifold(Transform parent, string objName, InkBlitzArenaSettings cfg)
        {
            var go = new GameObject(objName);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = Vector3.zero;
            go.transform.localRotation = Quaternion.identity;
            go.transform.localScale = Vector3.one;

            Mesh terrainMesh = GetOrCreateTerrainMesh(cfg);
            var mf = go.AddComponent<MeshFilter>();
            mf.sharedMesh = terrainMesh;

            var mr = go.AddComponent<MeshRenderer>();
            if (defaultFloorMaterial != null)
                mr.sharedMaterial = defaultFloorMaterial;

            var mc = go.AddComponent<MeshCollider>();
            mc.convex = false;
            mc.sharedMesh = terrainMesh;

            paintableFloorRenderers.Add(mr);
        }

        private void CreateStaticWall(Transform parent, string objName, Vector3 localPos, Vector3 scale)
        {
            GameObject go = GameObject.CreatePrimitive(PrimitiveType.Cube);
            go.name = objName;
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
            go.transform.localScale = scale;
            if (wallMaterial != null)
                go.GetComponent<MeshRenderer>().sharedMaterial = wallMaterial;
        }

        private void CreateCoverBlock(Transform parent, string objName, int arenaIndex, int entityId, Vector3 localPos, Vector3 scale, float yawDeg = 0f)
        {
            GameObject go = GameObject.CreatePrimitive(PrimitiveType.Cube);
            go.name = objName;
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
            go.transform.localRotation = Quaternion.Euler(0f, yawDeg, 0f);
            go.transform.localScale = scale;
            if (coverMaterial != null)
                go.GetComponent<MeshRenderer>().sharedMaterial = coverMaterial;

            var tag = go.AddComponent<UniversalSemanticEntityTag>();
            tag.entityId = entityId;
            tag.arenaIndex = arenaIndex;
            tag.teamId = 0;
            tag.baseKind = UniversalEntityKind.CoverOrFriendlyRefuge;
            tag.boundingRadius = Mathf.Max(0.85f, 0.45f * Mathf.Max(scale.x, scale.z));
        }

        private void CreatePedestal(Transform parent, string objName, int arenaIndex, int entityId, int teamId,
            Vector3 localGroundPos, Material mat, Color fallbackColor)
        {
            // Flush low-bevel Goal Pad seated smoothly into the 1.35m Citadel Summit (zero vertical step snap!)
            var root = new GameObject(objName);
            root.transform.SetParent(parent, false);
            root.transform.localPosition = new Vector3(localGroundPos.x, localGroundPos.y, localGroundPos.z);

            var tag = root.AddComponent<UniversalSemanticEntityTag>();
            tag.entityId = entityId;
            tag.arenaIndex = arenaIndex;
            tag.teamId = teamId;
            tag.baseKind = UniversalEntityKind.DefendBasePedestal;
            tag.boundingRadius = 1.2f;

            Material chosenMat = mat;
            if (chosenMat == null && Application.isPlaying)
            {
                Shader sh = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
                chosenMat = new Material(sh);
                chosenMat.color = fallbackColor;
            }

            var baseStep = new GameObject("BaseStep");
            baseStep.transform.SetParent(root.transform, false);
            baseStep.transform.localPosition = Vector3.zero;
            var bmf = baseStep.AddComponent<MeshFilter>();
            bmf.sharedMesh = GetOrCreatePedestalMesh();
            var bmr = baseStep.AddComponent<MeshRenderer>();
            if (chosenMat != null)
                bmr.sharedMaterial = chosenMat;

            GameObject plate = GameObject.CreatePrimitive(PrimitiveType.Cube);
            plate.name = "GoalPlate";
            plate.transform.SetParent(root.transform, false);
            plate.transform.localPosition = new Vector3(0f, 0.058f, 0f);
            plate.transform.localScale = new Vector3(1.18f, 0.024f, 1.18f);
            Collider plateCol = plate.GetComponent<Collider>();
            if (plateCol != null)
            {
                if (Application.isPlaying) Destroy(plateCol);
                else DestroyImmediate(plateCol);
            }
            if (chosenMat != null)
                plate.GetComponent<MeshRenderer>().sharedMaterial = chosenMat;
        }

        private void CreateBlitzCoreObjective(Transform parent, string objName, int arenaIndex, int entityId, Vector3 localPos)
        {
            var go = new GameObject(objName);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;

            var tag = go.AddComponent<UniversalSemanticEntityTag>();
            tag.entityId = entityId;
            tag.arenaIndex = arenaIndex;
            tag.teamId = 0;
            tag.baseKind = UniversalEntityKind.PrimaryObjective;
            tag.boundingRadius = 0.85f;

            var rm = go.AddComponent<BlitzCoreObjective>();
            rm.entityTag = tag;
            rm.templateShieldMaterial = objectiveShieldMaterial;
            rm.EnsureVisualChildren();

            if (objectiveMaterial != null && rm.coreVisual != null)
            {
                var mr = rm.coreVisual.GetComponent<MeshRenderer>();
                if (mr != null) mr.sharedMaterial = objectiveMaterial;
            }
            if (objectiveShieldMaterial != null && rm.shieldVisual != null)
            {
                var smr = rm.shieldVisual.GetComponent<MeshRenderer>();
                if (smr != null) smr.sharedMaterial = objectiveShieldMaterial;
            }
        }

        private void CreateDeflectPowerOrb(Transform parent, string objName, int arenaIndex, int entityId, Vector3 deckSurfaceLocal, InkBlitzArenaSettings cfg)
        {
            float surfY = SampleTerrainHeightLocal(deckSurfaceLocal.x, deckSurfaceLocal.z, cfg);
            var go = new GameObject(objName);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = new Vector3(deckSurfaceLocal.x, surfY + 0.68f, deckSurfaceLocal.z);

            var tag = go.AddComponent<UniversalSemanticEntityTag>();
            tag.entityId = entityId;
            tag.arenaIndex = arenaIndex;
            tag.teamId = 0;
            tag.baseKind = UniversalEntityKind.ResourceOrPickup;
            tag.boundingRadius = 0.65f;

            var pickup = go.AddComponent<DeflectPowerPickup>();
            pickup.entityTag = tag;
            pickup.templateCoreMaterial = deflectOrbCoreMaterial;
            pickup.templateHaloMaterial = deflectOrbHaloMaterial;
            pickup.EnsureVisualChildren();

            if (deflectOrbCoreMaterial != null)
            {
                if (pickup.coreVisual != null)
                {
                    var mr = pickup.coreVisual.GetComponent<MeshRenderer>();
                    if (mr != null) mr.sharedMaterial = deflectOrbCoreMaterial;
                }
                if (pickup.basePadVisual != null)
                {
                    var pmr = pickup.basePadVisual.GetComponent<MeshRenderer>();
                    if (pmr != null) pmr.sharedMaterial = deflectOrbCoreMaterial;
                }
            }
            if (deflectOrbHaloMaterial != null && pickup.haloVisual != null)
            {
                var hmr = pickup.haloVisual.GetComponent<MeshRenderer>();
                if (hmr != null) hmr.sharedMaterial = deflectOrbHaloMaterial;
            }
        }
    }
}
