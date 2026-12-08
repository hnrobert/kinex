---
name: manipulation
description: Move an object with an arm and a gripper or suction tool — where one stage ends and the next depends on an outcome, the height to grasp at, how the library times a move, and what to measure before going on.
---

# Move an object

Work in stages: approach, grasp, lift, carry, place, retreat. End an exec where
the next action depends on an outcome, and finish it with the measurements and
camera images that decide the next one. Stages that cannot fail separately, such
as a carry and the retreat that follows it, share one exec.

## Before moving

Find every target while the gripper is empty and nothing occludes it, the place
target included: the arm and the held object hide them later. Measure each to the
precision its grasp needs and go on; a finer estimate spends time the gripper
cannot use.

The profiles hold the arm's `home` and limits, the gripper's open and closed
positions and `frames.tcp` with its approach axis; `device(...).describe()` says
how each operation takes a command and how long it takes to settle. Read them
before planning.

When the tool may rest on or touch something, retract along its approach axis
first, with `lib.motion.cartesian`, before any longer move.

Plan with the library and let it time the motion: `lib.motion.trajectory` in joint
space between poses clear of objects, `lib.motion.cartesian` to approach, lift,
insert or retract. Seed IK with the measured positions. An `IKError` whose reason
is `posture_change` asks for another approach — a tilt, a free axis, another grasp
point — not for the swing it names.

## Grasp

Approach top-down when IK reaches it, and descend to the grasp height: the
object's middle, or just above the surface for one that lies flat. The top of the
object is a height for vision, not for the tool. Put the TCP's approach axis along
the motion and its closing axis across the object's narrow width.

Command the grip, wait on the world as long as the operation takes to settle,
then read `grasped`. A gripper without it is read by its measured grip position:
one stalled well short of closed holds something, and one at closed closed on
nothing.

Lift a little and check again. A grasp that holds on the table can slip as the
object leaves it; when nothing is held, open, look again and choose a different
grasp rather than repeat the one that missed.

Read fresh `joint_state` after a gripper command or a touch before planning from
it: either can deflect the arm.

## Place

Descend vertically to the release height, release, and retreat vertically before
any other motion; over a rim, release above it. Wait on the world until the
object's measured position stops changing, or a moment longer when nothing
measures it. Then confirm the placement by measurement, its position from a
detector or from depth, and with an image: a sent command or a returned pose is
not the result.

A task with several objects repeats these stages per object. An action that
already works reliably, such as a verified pick and place, is one stage.

## Two arms and time

To pass an object between arms, set it on a clear surface, let go and look again
in preference to a handover in the air, which needs both arms right at once. Run
the arms at the same time only for stages that do not depend on each other, with
`asyncio.gather` over one coroutine per arm.

`world.now()` reports the time budget. Keep most of it for acting: when what is
left is about what one more attempt needs, stop exploring and use the best plan
you have.

## When a stage keeps failing

After two failures of one stage, change the approach: another grasp point, axis
or tilt, a slower speed fraction, or a different intermediate pose. Retuning the
same numbers rarely turns a miss into a grasp.

Ask a `subagent` what happened from the images of the last attempt alone, without
your plan or your code, and compare its account with what you measured.
