#pragma once

#include <gtsam/base/Matrix.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

#include <functional>

namespace lio_sam
{

class VelocityFactorBase
{
protected:
    static gtsam::Matrix numericalPoseJacobian(
        const std::function<gtsam::Vector(const gtsam::Pose3&, const gtsam::Vector3&)>& errorFunction,
        const gtsam::Pose3& pose,
        const gtsam::Vector3& velocity)
    {
        const double eps = 1e-6;
        const gtsam::Vector error = errorFunction(pose, velocity);
        gtsam::Matrix H(error.size(), 6);

        for (int i = 0; i < 6; ++i)
        {
            gtsam::Vector6 delta = gtsam::Vector6::Zero();
            delta(i) = eps;
            const gtsam::Vector errPlus = errorFunction(pose.retract(delta), velocity);
            delta(i) = -eps;
            const gtsam::Vector errMinus = errorFunction(pose.retract(delta), velocity);
            H.col(i) = (errPlus - errMinus) / (2.0 * eps);
        }

        return H;
    }

    static gtsam::Matrix numericalVelocityJacobian(
        const std::function<gtsam::Vector(const gtsam::Pose3&, const gtsam::Vector3&)>& errorFunction,
        const gtsam::Pose3& pose,
        const gtsam::Vector3& velocity)
    {
        const double eps = 1e-6;
        const gtsam::Vector error = errorFunction(pose, velocity);
        gtsam::Matrix H(error.size(), 3);

        for (int i = 0; i < 3; ++i)
        {
            gtsam::Vector3 delta = gtsam::Vector3::Zero();
            delta(i) = eps;
            const gtsam::Vector errPlus = errorFunction(pose, velocity + delta);
            delta(i) = -eps;
            const gtsam::Vector errMinus = errorFunction(pose, velocity + delta);
            H.col(i) = (errPlus - errMinus) / (2.0 * eps);
        }

        return H;
    }
};

class RadarVelocityFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector3>, private VelocityFactorBase
{
public:
    RadarVelocityFactor(
        gtsam::Key poseKey,
        gtsam::Key velocityKey,
        double measuredForwardVelocity,
        const gtsam::Rot3& body_R_radar,
        const gtsam::SharedNoiseModel& model)
        : gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector3>(model, poseKey, velocityKey),
          measuredForwardVelocity_(measuredForwardVelocity),
          body_R_radar_(body_R_radar)
    {
    }

    gtsam::Vector evaluateError(
        const gtsam::Pose3& pose,
        const gtsam::Vector3& velocity,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override
    {
        auto errorFunction = [this](const gtsam::Pose3& p, const gtsam::Vector3& v) {
            const gtsam::Vector3 bodyVelocity = p.rotation().unrotate(v);
            const gtsam::Vector3 radarVelocity = body_R_radar_.unrotate(bodyVelocity);
            return (gtsam::Vector(1) << radarVelocity.x() - measuredForwardVelocity_).finished();
        };

        if (H1)
            *H1 = numericalPoseJacobian(errorFunction, pose, velocity);
        if (H2)
            *H2 = numericalVelocityJacobian(errorFunction, pose, velocity);

        return errorFunction(pose, velocity);
    }

private:
    double measuredForwardVelocity_;
    gtsam::Rot3 body_R_radar_;
};

class WheelVelocityFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector3>, private VelocityFactorBase
{
public:
    WheelVelocityFactor(
        gtsam::Key poseKey,
        gtsam::Key velocityKey,
        double measuredForwardVelocity,
        const gtsam::SharedNoiseModel& model)
        : gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector3>(model, poseKey, velocityKey),
          measuredForwardVelocity_(measuredForwardVelocity)
    {
    }

    gtsam::Vector evaluateError(
        const gtsam::Pose3& pose,
        const gtsam::Vector3& velocity,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override
    {
        auto errorFunction = [this](const gtsam::Pose3& p, const gtsam::Vector3& v) {
            const gtsam::Vector3 bodyVelocity = p.rotation().unrotate(v);
            return (gtsam::Vector(1) << bodyVelocity.x() - measuredForwardVelocity_).finished();
        };

        if (H1)
            *H1 = numericalPoseJacobian(errorFunction, pose, velocity);
        if (H2)
            *H2 = numericalVelocityJacobian(errorFunction, pose, velocity);

        return errorFunction(pose, velocity);
    }

private:
    double measuredForwardVelocity_;
};

class NonholonomicVelocityFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector3>, private VelocityFactorBase
{
public:
    NonholonomicVelocityFactor(
        gtsam::Key poseKey,
        gtsam::Key velocityKey,
        const gtsam::SharedNoiseModel& model)
        : gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector3>(model, poseKey, velocityKey)
    {
    }

    gtsam::Vector evaluateError(
        const gtsam::Pose3& pose,
        const gtsam::Vector3& velocity,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override
    {
        auto errorFunction = [](const gtsam::Pose3& p, const gtsam::Vector3& v) {
            const gtsam::Vector3 bodyVelocity = p.rotation().unrotate(v);
            return (gtsam::Vector(2) << bodyVelocity.y(), bodyVelocity.z()).finished();
        };

        if (H1)
            *H1 = numericalPoseJacobian(errorFunction, pose, velocity);
        if (H2)
            *H2 = numericalVelocityJacobian(errorFunction, pose, velocity);

        return errorFunction(pose, velocity);
    }
};

class LongitudinalDisplacementFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>
{
public:
    LongitudinalDisplacementFactor(
        gtsam::Key previousPoseKey,
        gtsam::Key currentPoseKey,
        double measuredForwardDisplacement,
        const gtsam::SharedNoiseModel& model)
        : gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>(
              model, previousPoseKey, currentPoseKey),
          measuredForwardDisplacement_(measuredForwardDisplacement)
    {
    }

    gtsam::Vector evaluateError(
        const gtsam::Pose3& previousPose,
        const gtsam::Pose3& currentPose,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override
    {
        auto errorFunction = [this](
                                 const gtsam::Pose3& p1,
                                 const gtsam::Pose3& p2) {
            const gtsam::Point3 localTranslation =
                p1.rotation().unrotate(p2.translation() - p1.translation());
            return (gtsam::Vector(1) <<
                    localTranslation.x() - measuredForwardDisplacement_).finished();
        };

        const double eps = 1e-6;
        if (H1)
        {
            H1->resize(1, 6);
            for (int i = 0; i < 6; ++i)
            {
                gtsam::Vector6 delta = gtsam::Vector6::Zero();
                delta(i) = eps;
                const gtsam::Vector errPlus =
                    errorFunction(previousPose.retract(delta), currentPose);
                delta(i) = -eps;
                const gtsam::Vector errMinus =
                    errorFunction(previousPose.retract(delta), currentPose);
                H1->col(i) = (errPlus - errMinus) / (2.0 * eps);
            }
        }
        if (H2)
        {
            H2->resize(1, 6);
            for (int i = 0; i < 6; ++i)
            {
                gtsam::Vector6 delta = gtsam::Vector6::Zero();
                delta(i) = eps;
                const gtsam::Vector errPlus =
                    errorFunction(previousPose, currentPose.retract(delta));
                delta(i) = -eps;
                const gtsam::Vector errMinus =
                    errorFunction(previousPose, currentPose.retract(delta));
                H2->col(i) = (errPlus - errMinus) / (2.0 * eps);
            }
        }

        return errorFunction(previousPose, currentPose);
    }

private:
    double measuredForwardDisplacement_;
};

} // namespace lio_sam
