// HeuristicSparringBot.cs — Honest 1st-person sparring bot for 1v1 BlitzCore playtesting
using UnityEngine;
using UniversalBrain3D;

namespace InkBlitz3D
{
    [RequireComponent(typeof(InkBlitzPlayerAgent))]
    public class HeuristicSparringBot : MonoBehaviour
    {
        public InkBlitzPlayerAgent agent;
        public bool enableHeuristicBot = true;
        public bool yieldWhenBrainConnected = true;

        private float _weavePhase;
        private bool _refillingTank;
        private int _footShotBurstCount;
        private int _committedBypassSide;
        private float _bypassHoldTimer;
        private Vector3 _stuckAnchorPos;
        private float _stuckTimer;

        private void Awake()
        {
            if (agent == null) agent = GetComponent<InkBlitzPlayerAgent>();
        }

        public void StepBot(float dt, InkBlitzArenaInstance arena)
        {
            if (!enableHeuristicBot || agent == null || arena == null || agent.isRespawning)
                return;
            if (yieldWhenBrainConnected && agent.brainBridge != null && agent.brainBridge.IsConnected)
                return;

            _weavePhase += dt * 2.2f;
            if (_bypassHoldTimer > 0f)
                _bypassHoldTimer = Mathf.Max(0f, _bypassHoldTimer - dt);
            _stuckTimer += dt;
            if (_stuckTimer >= 1.15f)
            {
                if (Vector3.Distance(agent.transform.position, _stuckAnchorPos) < 0.65f && !_refillingTank)
                {
                    _committedBypassSide = (_committedBypassSide != 0) ? -_committedBypassSide : ((agent.teamId > 0) ? 1 : -1);
                    _bypassHoldTimer = 2.0f;
                }
                _stuckAnchorPos = agent.transform.position;
                _stuckTimer = 0f;
            }
            var cfg = arena.settings ?? new InkBlitzArenaSettings();

            // 1. Tank management
            if (!agent.isCarryingObjective)
            {
                if (agent.InkTank01 < 0.20f)
                    _refillingTank = true;
                else if (agent.InkTank01 >= 0.75f)
                    _refillingTank = false;

                if (_refillingTank)
                {
                    if (agent.lastFloorValence > 0.25f)
                    {
                        agent.ApplyExternalCommand(agent.transform.position, 0.5f, UniversalBrainBridge3D.VERB_IDLE_OBSERVE,
                            (agent.teamId > 0) ? 0f : Mathf.PI, -0.05f);
                        return;
                    }
                    else if (_footShotBurstCount < 3 && agent.CanCommitNow)
                    {
                        _footShotBurstCount++;
                        agent.ApplyExternalCommand(agent.transform.position, 0.5f, UniversalBrainBridge3D.VERB_RELEASE_PLACE,
                            (agent.teamId > 0) ? 0f : Mathf.PI, -0.75f);
                        return;
                    }
                }
                else
                {
                    _footShotBurstCount = 0;
                }
            }

            // 2. Locate visible opponent (no wallhacks!)
            InkBlitzPlayerAgent visibleEnemy = FindVisibleOpponent(arena, cfg);

            // 3. Carrier push toward Enemy Pedestal
            if (agent.isCarryingObjective)
            {
                Vector3 goalLocal = (agent.teamId > 0) ? cfg.teamBPedestalLocal : cfg.teamAPedestalLocal;
                Vector3 goalWorld = arena.transform.position + goalLocal;
                Vector3 toGoal = goalWorld - agent.transform.position;
                float distGoal = new Vector2(toGoal.x, toGoal.z).magnitude;

                bool preferOuterSlope = (cfg.stageId == 3)
                    && (visibleEnemy != null && Vector3.Distance(agent.transform.position, visibleEnemy.transform.position) < 8.5f
                        || Mathf.Abs(agent.transform.position.x - arena.transform.position.x) > 9.6f);
                Vector3 navTarget = ResolveStage3NavTarget(agent.transform.position, goalWorld, arena, cfg, preferOuterSlope);
                Vector3 moveTarget = navTarget;
                if (distGoal > 3.5f && cfg.stageId != 3)
                    moveTarget += Vector3.right * (Mathf.Sin(_weavePhase) * 1.6f);
                moveTarget = SteerAroundLocalObstacle(agent.transform.position, moveTarget);

                Vector3 aimPos = (visibleEnemy != null && Vector3.Distance(agent.transform.position, visibleEnemy.transform.position) <= 9.5f)
                    ? ComputeLeadAimPoint(agent, visibleEnemy, cfg.blitzCoreProjectileSpeedMps, cfg.projectileGravityMps2)
                    : navTarget + Vector3.up * 0.5f;

                ComputeAimAngles(agent, aimPos, out float yaw, out float pitch);
                bool shouldShoot = agent.CanCommitNow &&
                                   ((visibleEnemy != null && Vector3.Distance(agent.transform.position, visibleEnemy.transform.position) <= 9.5f) ||
                                    (agent.lastFloorValence <= 0.25f && distGoal > 2.2f));
                int verb = shouldShoot
                    ? UniversalBrainBridge3D.VERB_RELEASE_PLACE
                    : (agent.lastFloorValence > 0.25f ? UniversalBrainBridge3D.VERB_EVADE_HAZARD : UniversalBrainBridge3D.VERB_APPROACH_HOVER);
                agent.ApplyExternalCommand(moveTarget, 1.0f, verb, yaw, pitch);
                return;
            }

            // 4. Intercept Enemy BlitzCore Carrier
            BlitzCoreObjective rm = arena.blitzCore;
            if (rm != null && rm.State == BlitzCoreState.Carried && rm.Carrier != null && rm.Carrier.teamId != agent.teamId)
            {
                InkBlitzPlayerAgent carrier = rm.Carrier;
                Vector3 toCarrier = carrier.transform.position - agent.transform.position;
                float d = toCarrier.magnitude;
                Vector3 dir = d > 1e-3f ? toCarrier / d : Vector3.forward;
                Vector3 rawSpot = (d > 7.0f) ? carrier.transform.position : (carrier.transform.position - dir * 5.2f);
                Vector3 optimalSpot = SteerAroundLocalObstacle(
                    agent.transform.position,
                    ResolveStage3NavTarget(agent.transform.position, rawSpot, arena, cfg, preferOuterSlope: false));

                Vector3 leadPt = ComputeLeadAimPoint(agent, carrier, cfg.projectileSpeedMps, cfg.projectileGravityMps2);
                ComputeAimAngles(agent, leadPt, out float yaw, out float pitch);
                int verb = (d <= cfg.shotRangeM && agent.CanCommitNow)
                    ? UniversalBrainBridge3D.VERB_RELEASE_PLACE
                    : (agent.lastFloorValence > 0.25f ? UniversalBrainBridge3D.VERB_EVADE_HAZARD : UniversalBrainBridge3D.VERB_APPROACH_HOVER);
                agent.ApplyExternalCommand(optimalSpot, 1.0f, verb, yaw, pitch);
                return;
            }

            // 5. Contest Central / Dropped BlitzCore (or engage nearby enemy)
            float maxEngageR = Mathf.Max(5.5f, cfg.shotRangeM);
            if (visibleEnemy != null && Vector3.Distance(agent.transform.position, visibleEnemy.transform.position) <= maxEngageR)
            {
                float d = Vector3.Distance(agent.transform.position, visibleEnemy.transform.position);
                Vector3 dir = (visibleEnemy.transform.position - agent.transform.position).normalized;
                Vector3 strafe = Vector3.Cross(Vector3.up, dir) * Mathf.Sin(_weavePhase * 1.4f) * 2.2f;
                Vector3 moveTarget = visibleEnemy.transform.position - dir * 4.8f + strafe;

                Vector3 leadPt = ComputeLeadAimPoint(agent, visibleEnemy, cfg.projectileSpeedMps, cfg.projectileGravityMps2);
                ComputeAimAngles(agent, leadPt, out float yaw, out float pitch);
                int verb = agent.CanCommitNow ? UniversalBrainBridge3D.VERB_RELEASE_PLACE : UniversalBrainBridge3D.VERB_APPROACH_HOVER;
                agent.ApplyExternalCommand(moveTarget, 0.95f, verb, yaw, pitch);
                return;
            }

            if (rm != null)
            {
                Vector3 rmPos = rm.transform.position;
                float dRm = Vector3.Distance(agent.transform.position, rmPos);
                if (rm.State == BlitzCoreState.PickupReady)
                {
                    Vector3 navRm = ResolveStage3NavTarget(agent.transform.position, rmPos, arena, cfg, preferOuterSlope: false);
                    ComputeAimAngles(agent, navRm, out float yaw, out float pitch);
                    int verb = (agent.lastFloorValence > 0.25f)
                        ? UniversalBrainBridge3D.VERB_EVADE_HAZARD
                        : UniversalBrainBridge3D.VERB_APPROACH_HOVER;
                    agent.ApplyExternalCommand(SteerAroundLocalObstacle(agent.transform.position, navRm), 1.0f, verb, yaw, pitch);
                    return;
                }
                else
                {
                    bool hasCoreLos = HasClearLineOfFireToObjective(rm);
                    if (!hasCoreLos)
                    {
                        if (cfg.stageId == 3)
                        {
                            Vector3 navCore = SteerAroundLocalObstacle(
                                agent.transform.position,
                                ResolveStage3NavTarget(agent.transform.position, rmPos, arena, cfg, preferOuterSlope: false));
                            ComputeAimAngles(agent, navCore + Vector3.up * 0.25f, out float s3Yaw, out float s3Pitch);
                            bool paintS3 = agent.lastFloorValence <= 0.20f && agent.CanCommitNow && agent.InkTank01 > 0.35f;
                            int s3Verb = paintS3
                                ? UniversalBrainBridge3D.VERB_RELEASE_PLACE
                                : (agent.lastFloorValence > 0.25f ? UniversalBrainBridge3D.VERB_EVADE_HAZARD : UniversalBrainBridge3D.VERB_APPROACH_HOVER);
                            agent.ApplyExternalCommand(navCore, 1.0f, s3Verb, s3Yaw, paintS3 ? -0.22f : s3Pitch);
                            return;
                        }
                        // Core is occluded by a Stage-2 central baffle wall: do NOT park at 4.6m behind the wall
                        // shooting into concrete! Flank around the open wing until clear line-of-fire is established.
                        if (_committedBypassSide == 0 || _bypassHoldTimer <= 0f)
                        {
                            float localX = agent.transform.position.x - arena.transform.position.x;
                            _committedBypassSide = (Mathf.Abs(localX) > 0.5f)
                                ? (localX >= 0f ? 1 : -1)
                                : ((agent.teamId > 0) ? -1 : 1);
                            _bypassHoldTimer = 2.2f;
                        }
                        Vector3 flankWp = new Vector3(
                            arena.transform.position.x + _committedBypassSide * 5.25f,
                            rmPos.y,
                            Mathf.Lerp(agent.transform.position.z, rmPos.z, 0.72f));
                        Vector3 steerWp = SteerAroundLocalObstacle(agent.transform.position, flankWp);
                        ComputeAimAngles(agent, steerWp + Vector3.up * 0.25f, out float fYaw, out float fPitch);
                        bool paintAhead = agent.lastFloorValence <= 0.20f && agent.CanCommitNow && agent.InkTank01 > 0.35f;
                        int fVerb = paintAhead
                            ? UniversalBrainBridge3D.VERB_RELEASE_PLACE
                            : (agent.lastFloorValence > 0.25f ? UniversalBrainBridge3D.VERB_EVADE_HAZARD : UniversalBrainBridge3D.VERB_APPROACH_HOVER);
                        agent.ApplyExternalCommand(steerWp, 1.0f, fVerb, fYaw, paintAhead ? -0.22f : fPitch);
                        return;
                    }

                    Vector3 dir = (rmPos - agent.transform.position).normalized;
                    float safeStandoff = (rm.IsDetonationFuseActive && rm.FusePopTeam != agent.teamId) ? 4.8f : 4.6f;
                    Vector3 standOff = rmPos - dir * safeStandoff + Vector3.Cross(Vector3.up, dir) * Mathf.Sin(_weavePhase) * 1.2f;
                    ComputeAimAngles(agent, rmPos + Vector3.up * 0.15f, out float yaw, out float pitch);
                    int verb = (!rm.IsDetonationFuseActive && dRm <= maxEngageR && agent.CanCommitNow)
                        ? UniversalBrainBridge3D.VERB_RELEASE_PLACE
                        : (agent.lastFloorValence > 0.25f ? UniversalBrainBridge3D.VERB_EVADE_HAZARD : UniversalBrainBridge3D.VERB_APPROACH_HOVER);
                    Vector3 rawTgt = dRm <= 5.6f ? standOff : rmPos;
                    agent.ApplyExternalCommand(SteerAroundLocalObstacle(agent.transform.position, rawTgt), 0.95f, verb, yaw, pitch);
                    return;
                }
            }
        }

        private bool HasClearLineOfFireToObjective(BlitzCoreObjective rm)
        {
            if (rm == null || agent == null)
                return false;
            Vector3 origin = agent.eyePivot != null ? agent.eyePivot.position : agent.transform.position + Vector3.up * 1.05f;
            Vector3 target = rm.transform.position + Vector3.up * 0.25f;
            Vector3 delta = target - origin;
            float dist = delta.magnitude;
            if (dist < 0.8f)
                return true;
            float checkDist = Mathf.Max(0.4f, dist - Mathf.Max(0.85f, rm.EffectiveShieldHitRadiusM + 0.2f));
            if (Physics.Raycast(origin, delta / dist, out RaycastHit hit, checkDist, ~0, QueryTriggerInteraction.Ignore))
            {
                if (hit.transform == agent.transform || hit.transform.IsChildOf(agent.transform))
                    return true;
                if (hit.collider.GetComponentInParent<BlitzCoreObjective>() != null)
                    return true;
                if (hit.collider.GetComponentInParent<InkBlitzPlayerAgent>() != null)
                    return true;
                return false;
            }
            return true;
        }

        // Stage 3 180-deg symmetric polyline waypoints (North pocket neck route & West outer grounded slope route)
        private static readonly Vector2[] s_s3NeckToNorthPocket =
        {
            new Vector2(-4.4f, 11.4f),
            new Vector2(-4.8f, 17.8f),
            new Vector2(-1.0f, 21.4f),
            new Vector2( 2.8f, 20.4f),
        };

        private static readonly Vector2[] s_s3OuterSlopeToNorthPocket =
        {
            new Vector2( -9.2f, -2.0f),
            new Vector2(-14.8f,  2.8f),
            new Vector2(-15.9f,  8.0f),
            new Vector2(-15.7f, 13.8f),
            new Vector2(-13.6f, 19.8f),
            new Vector2( -8.8f, 23.7f),
            new Vector2( -1.2f, 23.2f),
            new Vector2(  2.2f, 20.8f),
        };

        private static bool HasClearWalkLineXZ(Vector3 fromWorld, Vector3 toWorld)
        {
            Vector3 flat = toWorld - fromWorld;
            flat.y = 0f;
            float dist = flat.magnitude;
            if (dist < 1.2f) return true;
            Vector3 origin = fromWorld + Vector3.up * 0.90f;
            Vector3 dir = flat / dist;
            if (Physics.SphereCast(origin, 0.32f, dir, out RaycastHit hit, dist - 0.55f, ~0, QueryTriggerInteraction.Ignore))
            {
                if (Mathf.Abs(hit.normal.y) < 0.40f
                    && hit.collider.GetComponentInParent<InkBlitzPlayerAgent>() == null
                    && hit.collider.GetComponentInParent<BlitzCoreObjective>() == null)
                    return false;
            }
            return true;
        }

        private static Vector3 PickNextPolylineWaypoint(Vector3 arenaOrigin, Vector2 selfLoc, Vector2 destLoc, Vector2[] pts, float sign)
        {
            int bestIdx = 0;
            float bestD = float.MaxValue;
            for (int i = 0; i < pts.Length; i++)
            {
                Vector2 wp = pts[i] * sign;
                float d = Vector2.Distance(selfLoc, wp);
                if (d < bestD)
                {
                    bestD = d;
                    bestIdx = i;
                }
            }
            // Advance along polyline if already close to current node or past it toward next node
            int nextIdx = bestIdx;
            if (bestD < 2.6f && bestIdx + 1 < pts.Length)
                nextIdx = bestIdx + 1;
            else if (bestIdx + 1 < pts.Length)
            {
                Vector2 wpCur = pts[bestIdx] * sign;
                Vector2 wpNxt = pts[bestIdx + 1] * sign;
                if (Vector2.Dot(selfLoc - wpCur, wpNxt - wpCur) > 0f)
                    nextIdx = bestIdx + 1;
            }
            Vector2 chosen = pts[nextIdx] * sign;
            if (Vector2.Distance(selfLoc, destLoc) < Vector2.Distance(chosen, destLoc) + 0.5f && nextIdx == pts.Length - 1)
                return arenaOrigin + new Vector3(destLoc.x, 0f, destLoc.y);
            return arenaOrigin + new Vector3(chosen.x, 0f, chosen.y);
        }

        private Vector3 ResolveStage3NavTarget(Vector3 selfWorld, Vector3 destWorld, InkBlitzArenaInstance arena, InkBlitzArenaSettings cfg, bool preferOuterSlope)
        {
            if (cfg == null || cfg.stageId != 3 || arena == null)
                return destWorld;

            Vector3 arenaOrigin = arena.transform.position;
            Vector2 selfLoc = new Vector2(selfWorld.x - arenaOrigin.x, selfWorld.z - arenaOrigin.z);
            Vector2 destLoc = new Vector2(destWorld.x - arenaOrigin.x, destWorld.z - arenaOrigin.z);
            if (Vector2.Distance(selfLoc, destLoc) < 2.8f || HasClearWalkLineXZ(selfWorld, destWorld))
                return destWorld;

            // 1. Entering North (+1) or South (-1) hooked goal pocket from central arena or outer slope
            if (Mathf.Abs(destLoc.y) > 13.0f)
            {
                float pocketSign = (destLoc.y >= 0f) ? 1f : -1f;
                bool alreadyInTargetPocket = (selfLoc.y * pocketSign > 14.2f) && (Mathf.Abs(selfLoc.x) < 9.5f);
                if (alreadyInTargetPocket)
                {
                    // Progressive anti-deadlock wrap-around around central oval pocket island ((-0.8, 19.1) * pocketSign):
                    // Once past the island X-band toward the goal tip, head straight to destLoc; otherwise aim PAST the island's far shoulder!
                    Vector2 isl = new Vector2(-0.8f, 19.1f) * pocketSign;
                    float goalDirX = Mathf.Sign(destLoc.x - isl.x);
                    if (Mathf.Abs(goalDirX) < 0.1f) goalDirX = pocketSign;
                    float progressPastIsland = (selfLoc.x - isl.x) * goalDirX;
                    if (progressPastIsland >= 1.15f)
                        return destWorld;

                    // Pick outer (back-wall) lane or inner (notch-side) lane, with forward X lead (+1.65m past island center) so bot NEVER stalls beside island!
                    float forwardX = isl.x + goalDirX * 1.65f;
                    Vector2 outerLaneWp = new Vector2(forwardX, isl.y + 2.35f * pocketSign);
                    Vector2 innerLaneWp = new Vector2(forwardX, isl.y - 2.35f * pocketSign);
                    Vector2 chosen = (Vector2.Distance(selfLoc, outerLaneWp) <= Vector2.Distance(selfLoc, innerLaneWp) + 0.45f)
                        ? outerLaneWp
                        : innerLaneWp;
                    if (Vector2.Distance(selfLoc, chosen) < 1.55f)
                        return destWorld;
                    return arenaOrigin + new Vector3(chosen.x, 0f, chosen.y);
                }

                bool onOuterSide = (selfLoc.x * pocketSign < -9.5f);
                Vector2[] route = (onOuterSide || preferOuterSlope) ? s_s3OuterSlopeToNorthPocket : s_s3NeckToNorthPocket;
                return PickNextPolylineWaypoint(arenaOrigin, selfLoc, destLoc, route, pocketSign);
            }

            // 2. Exiting a hooked pocket back into the central arena (e.g. contesting center BlitzCore)
            if (Mathf.Abs(selfLoc.y) > 13.8f && Mathf.Abs(selfLoc.x) < 10.0f)
            {
                float selfSign = (selfLoc.y >= 0f) ? 1f : -1f;
                Vector2 neckOut = new Vector2(-4.4f, 10.2f) * selfSign;
                Vector2 neckMouth = new Vector2(-4.8f, 17.4f) * selfSign;
                Vector2 wp = (selfLoc.x * selfSign > -1.5f) ? neckMouth : neckOut;
                return arenaOrigin + new Vector3(wp.x, 0f, wp.y);
            }

            // 3. Returning from outer grounded curved slope back into central arena via side gate
            if (Mathf.Abs(selfLoc.x) > 10.0f)
            {
                float sideSign = (selfLoc.x < 0f) ? 1f : -1f; // +1 for West outer slope, -1 for East
                Vector2 sideGate = new Vector2(-9.2f, -2.0f) * sideSign;
                if (selfLoc.y * sideSign > 10.5f)
                {
                    Vector2 midSlope = new Vector2(-15.7f, 8.0f) * sideSign;
                    return arenaOrigin + new Vector3(midSlope.x, 0f, midSlope.y);
                }
                return arenaOrigin + new Vector3(sideGate.x, 0f, sideGate.y);
            }

            return destWorld;
        }

        private Vector3 SteerAroundLocalObstacle(Vector3 selfPos, Vector3 targetPos)
        {
            Vector3 flat = targetPos - selfPos;
            flat.y = 0f;
            float dist = flat.magnitude;
            if (dist < 0.8f) return targetPos;
            Vector3 dir = flat / dist;
            Vector3 origin = selfPos + Vector3.up * 0.85f;
            if (Physics.SphereCast(origin, 0.38f, dir, out RaycastHit hit, Mathf.Min(2.8f, dist), ~0, QueryTriggerInteraction.Ignore))
            {
                if (Mathf.Abs(hit.normal.y) < 0.35f
                    && hit.collider.GetComponentInParent<InkBlitzPlayerAgent>() == null
                    && hit.collider.GetComponentInParent<BlitzCoreObjective>() == null)
                {
                    Vector3 n = new Vector3(hit.normal.x, 0f, hit.normal.z).normalized;
                    Vector3 tangL = new Vector3(-n.z, 0f, n.x);
                    if (_committedBypassSide == 0)
                    {
                        _committedBypassSide = (Vector3.Dot(tangL, dir) >= 0f) ? 1 : -1;
                        _bypassHoldTimer = 1.6f;
                    }
                    Vector3 tang = (_committedBypassSide >= 0) ? tangL : -tangL;
                    return selfPos + (tang * 0.86f + n * 0.32f).normalized * Mathf.Min(3.4f, Mathf.Max(1.8f, dist));
                }
            }
            return targetPos;
        }

        private InkBlitzPlayerAgent FindVisibleOpponent(InkBlitzArenaInstance arena, InkBlitzArenaSettings cfg)
        {
            Vector3 eyePos = agent.eyePivot != null ? agent.eyePivot.position : agent.transform.position + Vector3.up * 1.1f;
            InkBlitzPlayerAgent best = null;
            float bestDist = 16.0f;

            for (int i = 0; i < arena.agents.Count; i++)
            {
                InkBlitzPlayerAgent other = arena.agents[i];
                if (other == null || !other.gameObject.activeSelf || other.teamId == agent.teamId || other.isRespawning)
                    continue;
                if (other.isSubmergedInFriendlyInk && !other.isCarryingObjective)
                    continue;

                Vector3 targetPt = other.transform.position + Vector3.up * 0.9f;
                Vector3 delta = targetPt - eyePos;
                float d = delta.magnitude;
                if (d > bestDist || d < 0.05f)
                    continue;

                if (!other.isCarryingObjective && Physics.Raycast(eyePos, delta / d, out RaycastHit hit, d - 0.5f, ~0, QueryTriggerInteraction.Ignore))
                {
                    if (hit.collider.GetComponentInParent<InkBlitzPlayerAgent>() != other)
                        continue;
                }

                bestDist = d;
                best = other;
            }
            return best;
        }

        private static Vector3 ComputeLeadAimPoint(InkBlitzPlayerAgent shooter, InkBlitzPlayerAgent target, float projSpeed, float gravity)
        {
            Vector3 origin = shooter.eyePivot != null ? shooter.eyePivot.position : shooter.transform.position + Vector3.up * 1.1f;
            Vector3 targetCenter = target.transform.position + Vector3.up * 0.85f;
            float dist = Vector3.Distance(origin, targetCenter);
            float t = dist / Mathf.Max(4f, projSpeed);
            Vector3 predicted = targetCenter + target.Velocity * t;
            predicted.y += Mathf.Clamp(0.5f * gravity * t * t, 0f, 1.5f);
            return predicted;
        }

        private static void ComputeAimAngles(InkBlitzPlayerAgent shooter, Vector3 targetWorldPoint, out float yawRad, out float pitchRad)
        {
            Vector3 origin = shooter.eyePivot != null ? shooter.eyePivot.position : shooter.transform.position + Vector3.up * 1.1f;
            Vector3 delta = targetWorldPoint - origin;
            yawRad = Mathf.Atan2(delta.x, delta.z);
            float horiz = Mathf.Max(1e-4f, Mathf.Sqrt(delta.x * delta.x + delta.z * delta.z));
            pitchRad = Mathf.Clamp(Mathf.Atan2(delta.y, horiz), -0.8f, 0.8f);
        }
    }
}
