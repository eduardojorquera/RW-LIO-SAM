#include "utility.h"
#include "radar_wheel_velocity_factors.h"

#include <geometry_msgs/TwistWithCovarianceStamped.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/inference/Symbol.h>

#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam_unstable/nonlinear/IncrementalFixedLagSmoother.h>

#include <cctype>
#include <initializer_list>

using gtsam::symbol_shorthand::X; // Pose3 (x,y,z,r,p,y)
using gtsam::symbol_shorthand::V; // Vel   (xdot,ydot,zdot)
using gtsam::symbol_shorthand::B; // Bias  (ax,ay,az,gx,gy,gz)

class TransformFusion : public ParamServer
{
public:
    std::mutex mtx;

    ros::Subscriber subImuOdometry;
    ros::Subscriber subLaserOdometry;

    ros::Publisher pubImuOdometry;
    ros::Publisher pubImuPath;

    Eigen::Affine3f lidarOdomAffine;
    Eigen::Affine3f imuOdomAffineFront;
    Eigen::Affine3f imuOdomAffineBack;

    tf::TransformListener tfListener;
    tf::StampedTransform lidar2Baselink;

    double lidarOdomTime = -1;
    deque<nav_msgs::Odometry> imuOdomQueue;

    TransformFusion()
    {
        if(lidarFrame != baselinkFrame)
        {
            try
            {
                tfListener.waitForTransform(lidarFrame, baselinkFrame, ros::Time(0), ros::Duration(3.0));
                tfListener.lookupTransform(lidarFrame, baselinkFrame, ros::Time(0), lidar2Baselink);
            }
            catch (tf::TransformException ex)
            {
                ROS_ERROR("%s",ex.what());
            }
        }

        subLaserOdometry = nh.subscribe<nav_msgs::Odometry>("lio_sam/mapping/odometry", 5, &TransformFusion::lidarOdometryHandler, this, ros::TransportHints().tcpNoDelay());
        subImuOdometry   = nh.subscribe<nav_msgs::Odometry>(odomTopic+"_incremental",   2000, &TransformFusion::imuOdometryHandler,   this, ros::TransportHints().tcpNoDelay());

        pubImuOdometry   = nh.advertise<nav_msgs::Odometry>(odomTopic, 2000);
        pubImuPath       = nh.advertise<nav_msgs::Path>    ("lio_sam/imu/path", 1);
    }

    Eigen::Affine3f odom2affine(nav_msgs::Odometry odom)
    {
        double x, y, z, roll, pitch, yaw;
        x = odom.pose.pose.position.x;
        y = odom.pose.pose.position.y;
        z = odom.pose.pose.position.z;
        tf::Quaternion orientation;
        tf::quaternionMsgToTF(odom.pose.pose.orientation, orientation);
        tf::Matrix3x3(orientation).getRPY(roll, pitch, yaw);
        return pcl::getTransformation(x, y, z, roll, pitch, yaw);
    }

    void lidarOdometryHandler(const nav_msgs::Odometry::ConstPtr& odomMsg)
    {
        std::lock_guard<std::mutex> lock(mtx);

        lidarOdomAffine = odom2affine(*odomMsg);

        lidarOdomTime = odomMsg->header.stamp.toSec();
    }

    void imuOdometryHandler(const nav_msgs::Odometry::ConstPtr& odomMsg)
    {
        // static tf
        static tf::TransformBroadcaster tfMap2Odom;
        static tf::Transform map_to_odom = tf::Transform(tf::createQuaternionFromRPY(0, 0, 0), tf::Vector3(0, 0, 0));
        tfMap2Odom.sendTransform(tf::StampedTransform(map_to_odom, odomMsg->header.stamp, mapFrame, odometryFrame));

        std::lock_guard<std::mutex> lock(mtx);

        imuOdomQueue.push_back(*odomMsg);

        // get latest odometry (at current IMU stamp)
        if (lidarOdomTime == -1)
            return;
        while (!imuOdomQueue.empty())
        {
            if (imuOdomQueue.front().header.stamp.toSec() <= lidarOdomTime)
                imuOdomQueue.pop_front();
            else
                break;
        }
        Eigen::Affine3f imuOdomAffineFront = odom2affine(imuOdomQueue.front());
        Eigen::Affine3f imuOdomAffineBack = odom2affine(imuOdomQueue.back());
        Eigen::Affine3f imuOdomAffineIncre = imuOdomAffineFront.inverse() * imuOdomAffineBack;
        Eigen::Affine3f imuOdomAffineLast = lidarOdomAffine * imuOdomAffineIncre;
        float x, y, z, roll, pitch, yaw;
        pcl::getTranslationAndEulerAngles(imuOdomAffineLast, x, y, z, roll, pitch, yaw);
        
        // publish latest odometry
        nav_msgs::Odometry laserOdometry = imuOdomQueue.back();
        laserOdometry.pose.pose.position.x = x;
        laserOdometry.pose.pose.position.y = y;
        laserOdometry.pose.pose.position.z = z;
        laserOdometry.pose.pose.orientation = tf::createQuaternionMsgFromRollPitchYaw(roll, pitch, yaw);
        pubImuOdometry.publish(laserOdometry);

        // publish tf
        static tf::TransformBroadcaster tfOdom2BaseLink;
        tf::Transform tCur;
        tf::poseMsgToTF(laserOdometry.pose.pose, tCur);
        if(lidarFrame != baselinkFrame)
            tCur = tCur * lidar2Baselink;
        tf::StampedTransform odom_2_baselink = tf::StampedTransform(tCur, odomMsg->header.stamp, odometryFrame, baselinkFrame);
        tfOdom2BaseLink.sendTransform(odom_2_baselink);

        // publish IMU path
        static nav_msgs::Path imuPath;
        static double last_path_time = -1;
        double imuTime = imuOdomQueue.back().header.stamp.toSec();
        if (imuTime - last_path_time > 0.1)
        {
            last_path_time = imuTime;
            geometry_msgs::PoseStamped pose_stamped;
            pose_stamped.header.stamp = imuOdomQueue.back().header.stamp;
            pose_stamped.header.frame_id = odometryFrame;
            pose_stamped.pose = laserOdometry.pose.pose;
            imuPath.poses.push_back(pose_stamped);
            while(!imuPath.poses.empty() && imuPath.poses.front().header.stamp.toSec() < lidarOdomTime - 1.0)
                imuPath.poses.erase(imuPath.poses.begin());
            if (pubImuPath.getNumSubscribers() != 0)
            {
                imuPath.header.stamp = imuOdomQueue.back().header.stamp;
                imuPath.header.frame_id = odometryFrame;
                pubImuPath.publish(imuPath);
            }
        }
    }
};

class IMUPreintegration : public ParamServer
{
public:

    std::mutex mtx;

    ros::Subscriber subImu;
    ros::Subscriber subOdometry;
    ros::Subscriber subRadar;
    ros::Subscriber subWheelOdom;
    ros::Publisher pubImuOdometry;

    bool systemInitialized = false;

    gtsam::noiseModel::Diagonal::shared_ptr priorPoseNoise;
    gtsam::noiseModel::Diagonal::shared_ptr priorVelNoise;
    gtsam::noiseModel::Diagonal::shared_ptr priorBiasNoise;
    gtsam::noiseModel::Diagonal::shared_ptr correctionNoise;
    gtsam::noiseModel::Diagonal::shared_ptr correctionNoise2;
    gtsam::Vector noiseModelBetweenBias;


    gtsam::PreintegratedImuMeasurements *imuIntegratorOpt_;
    gtsam::PreintegratedImuMeasurements *imuIntegratorImu_;

    std::deque<sensor_msgs::Imu> imuQueOpt;
    std::deque<sensor_msgs::Imu> imuQueImu;
    std::deque<geometry_msgs::TwistWithCovarianceStamped> radarQue;
    std::deque<nav_msgs::Odometry> wheelOdomQue;

    gtsam::Pose3 prevPose_;
    gtsam::Vector3 prevVel_;
    gtsam::NavState prevState_;
    gtsam::imuBias::ConstantBias prevBias_;

    gtsam::NavState prevStateOdom;
    gtsam::imuBias::ConstantBias prevBiasOdom;

    bool doneFirstOpt = false;
    bool stationaryLatched = false;
    bool velocityRecoveryActive = false;
    bool useExternalForwardMotion = false;
    bool haveLastExternalVelocity = false;
    double lastExternalVelocity = 0.0;
    double lastGraphCorrectionTime = -1.0;
    double lastImuT_imu = -1;
    double lastImuT_opt = -1;

    gtsam::ISAM2 optimizer;
    gtsam::NonlinearFactorGraph graphFactors;
    gtsam::Values graphValues;

    const double delta_t = 0;

    int key = 1;
    const size_t velocityBufferSize = 2000;
    gtsam::Rot3 body_R_radar;
    
    // T_bl: tramsform points from lidar frame to imu frame 
    gtsam::Pose3 imu2Lidar = gtsam::Pose3(gtsam::Rot3(1, 0, 0, 0), gtsam::Point3(-extTrans.x(), -extTrans.y(), -extTrans.z()));
    // T_lb: tramsform points from imu frame to lidar frame
    gtsam::Pose3 lidar2Imu = gtsam::Pose3(gtsam::Rot3(1, 0, 0, 0), gtsam::Point3(extTrans.x(), extTrans.y(), extTrans.z()));

    IMUPreintegration()
    {
        radarVelocityLoss = normalizeVelocityLoss(radarVelocityLoss, "huber", "radar");
        wheelVelocityLoss = normalizeVelocityLoss(wheelVelocityLoss, "cauchy", "wheel");
        forwardMotionSource = normalizeChoice(
            forwardMotionSource, "imu", "forwardMotionSource", {"imu", "external"});
        externalVelocityFallback = normalizeChoice(
            externalVelocityFallback, "imu", "externalVelocityFallback", {"imu", "hold"});
        useExternalForwardMotion = forwardMotionSource == "external";

        validateAccelerometerNoise(imuAccNoiseX, "imuAccNoiseX");
        validateAccelerometerNoise(imuAccNoiseY, "imuAccNoiseY");
        validateAccelerometerNoise(imuAccNoiseZ, "imuAccNoiseZ");
        if (externalVelocityTimeout <= 0.0 || !std::isfinite(externalVelocityTimeout))
        {
            ROS_WARN("Invalid externalVelocityTimeout=%.3f; using 0.15 s.",
                     externalVelocityTimeout);
            externalVelocityTimeout = 0.15;
        }
        if (externalDisplacementSigma <= 0.0 || !std::isfinite(externalDisplacementSigma))
        {
            ROS_WARN("Invalid externalDisplacementSigma=%.3f; using 0.05 m.",
                     externalDisplacementSigma);
            externalDisplacementSigma = 0.05;
        }
        if (useExternalForwardMotion && !useRadarFactor && !useWheelFactor)
            ROS_WARN("forwardMotionSource is external, but neither radar nor wheel factors are enabled.");

        subImu      = nh.subscribe<sensor_msgs::Imu>  (imuTopic,                   2000, &IMUPreintegration::imuHandler,      this, ros::TransportHints().tcpNoDelay());
        subOdometry = nh.subscribe<nav_msgs::Odometry>("lio_sam/mapping/odometry_incremental", 5,    &IMUPreintegration::odometryHandler, this, ros::TransportHints().tcpNoDelay());
        if (useRadarFactor)
            subRadar = nh.subscribe<geometry_msgs::TwistWithCovarianceStamped>(radarTopic, 2000, &IMUPreintegration::radarHandler, this, ros::TransportHints().tcpNoDelay());
        if (useWheelFactor)
            subWheelOdom = nh.subscribe<nav_msgs::Odometry>(wheelOdomTopic, 2000, &IMUPreintegration::wheelOdomHandler, this, ros::TransportHints().tcpNoDelay());

        pubImuOdometry = nh.advertise<nav_msgs::Odometry> (odomTopic+"_incremental", 2000);
        body_R_radar = gtsam::Rot3(radarExtrinsicRot);

        boost::shared_ptr<gtsam::PreintegrationParams> p = gtsam::PreintegrationParams::MakeSharedU(imuGravity);
        p->accelerometerCovariance = gtsam::Matrix33::Zero();
        p->accelerometerCovariance(0, 0) = pow(imuAccNoiseX, 2);
        p->accelerometerCovariance(1, 1) = pow(imuAccNoiseY, 2);
        p->accelerometerCovariance(2, 2) = pow(imuAccNoiseZ, 2);
        p->gyroscopeCovariance      = gtsam::Matrix33::Identity(3,3) * pow(imuGyrNoise, 2); // gyro white noise in continuous
        p->integrationCovariance    = gtsam::Matrix33::Identity(3,3) * pow(1e-4, 2); // error committed in integrating position from velocities
        gtsam::imuBias::ConstantBias prior_imu_bias((gtsam::Vector(6) << 0, 0, 0, 0, 0, 0).finished());; // assume zero initial bias

        priorPoseNoise  = gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector(6) << 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2).finished()); // rad,rad,rad,m, m, m
        priorVelNoise   = gtsam::noiseModel::Isotropic::Sigma(3, 1e4); // m/s
        priorBiasNoise  = gtsam::noiseModel::Isotropic::Sigma(6, 1e-3); // 1e-2 ~ 1e-3 seems to be good
        correctionNoise = gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector(6) << 0.05, 0.05, 0.05, 0.1, 0.1, 0.1).finished()); // rad,rad,rad,m, m, m
        correctionNoise2 = gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector(6) << 1, 1, 1, 1, 1, 1).finished()); // rad,rad,rad,m, m, m
        noiseModelBetweenBias = (gtsam::Vector(6) << imuAccBiasN, imuAccBiasN, imuAccBiasN, imuGyrBiasN, imuGyrBiasN, imuGyrBiasN).finished();
        
        imuIntegratorImu_ = new gtsam::PreintegratedImuMeasurements(p, prior_imu_bias); // setting up the IMU integration for IMU message thread
        imuIntegratorOpt_ = new gtsam::PreintegratedImuMeasurements(p, prior_imu_bias); // setting up the IMU integration for optimization        
    }

    string normalizeVelocityLoss(
        string loss,
        const string& fallback,
        const string& sensorName) const
    {
        std::transform(loss.begin(), loss.end(), loss.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        if (loss == "gaussian" || loss == "huber" || loss == "cauchy")
            return loss;

        ROS_WARN("Unknown %s velocity loss '%s'; using '%s'.",
                 sensorName.c_str(), loss.c_str(), fallback.c_str());
        return fallback;
    }

    string normalizeChoice(
        string value,
        const string& fallback,
        const string& parameterName,
        const std::initializer_list<string>& choices) const
    {
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        for (const string& choice : choices)
        {
            if (value == choice)
                return value;
        }

        ROS_WARN("Unknown %s '%s'; using '%s'.",
                 parameterName.c_str(), value.c_str(), fallback.c_str());
        return fallback;
    }

    void validateAccelerometerNoise(float& noise, const string& parameterName) const
    {
        if (std::isfinite(noise) && noise > 0.0f)
            return;

        ROS_WARN("Invalid %s=%.6g; using imuAccNoise=%.6g.",
                 parameterName.c_str(), noise, imuAccNoise);
        noise = imuAccNoise;
    }

    gtsam::SharedNoiseModel makeVelocityNoiseModel(
        const gtsam::SharedNoiseModel& gaussianNoise,
        const string& loss) const
    {
        if (loss == "gaussian")
            return gaussianNoise;
        if (loss == "huber")
            return gtsam::noiseModel::Robust::Create(
                gtsam::noiseModel::mEstimator::Huber::Create(1.345),
                gaussianNoise);

        return gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Cauchy::Create(2.3849),
            gaussianNoise);
    }

    void resetOptimization()
    {
        gtsam::ISAM2Params optParameters;
        optParameters.relinearizeThreshold = 0.1;
        optParameters.relinearizeSkip = 1;
        optimizer = gtsam::ISAM2(optParameters);

        gtsam::NonlinearFactorGraph newGraphFactors;
        graphFactors = newGraphFactors;

        gtsam::Values NewGraphValues;
        graphValues = NewGraphValues;
    }

    void resetParams()
    {
        lastImuT_imu = -1;
        doneFirstOpt = false;
        systemInitialized = false;
        stationaryLatched = false;
        velocityRecoveryActive = false;
        haveLastExternalVelocity = false;
        lastExternalVelocity = 0.0;
        lastGraphCorrectionTime = -1.0;
    }

    double clampSigma(double sigma, double sigmaMin, double sigmaMax) const
    {
        return std::max(sigmaMin, std::min(sigma, sigmaMax));
    }

    bool validForwardVelocity(double velocity, double covariance, double maxVelocityAbs, double& sigma, double sigmaMin, double sigmaMax) const
    {
        if (!std::isfinite(velocity) || !std::isfinite(covariance))
            return false;
        if (covariance <= 0.0 || std::fabs(velocity) > maxVelocityAbs)
            return false;

        sigma = clampSigma(std::sqrt(covariance), sigmaMin, sigmaMax);
        return std::isfinite(sigma) && sigma > 0.0;
    }

    bool selectExternalForwardVelocity(
        double queryTime,
        double& velocity,
        double& sigma,
        bool allowFallback = true)
    {
        bool radarValid = false;
        bool wheelValid = false;
        double radarVelocity = 0.0;
        double wheelVelocity = 0.0;
        double radarSigma = 0.0;
        double wheelSigma = 0.0;
        double bestRadarDiff = std::numeric_limits<double>::max();
        double bestWheelDiff = std::numeric_limits<double>::max();

        if (useRadarFactor)
        {
            for (const auto& message : radarQue)
            {
                const double diff = std::fabs(ROS_TIME(&message) - queryTime);
                if (diff < bestRadarDiff)
                {
                    double candidateSigma = 0.0;
                    if (validForwardVelocity(
                            message.twist.twist.linear.x,
                            message.twist.covariance[0],
                            radarMaxVelocityAbs,
                            candidateSigma,
                            radarSigmaMin,
                            radarSigmaMax))
                    {
                        bestRadarDiff = diff;
                        radarVelocity = message.twist.twist.linear.x;
                        radarSigma = candidateSigma;
                    }
                }
            }
            radarValid = bestRadarDiff <= externalVelocityTimeout;
        }

        if (useWheelFactor)
        {
            for (const auto& message : wheelOdomQue)
            {
                const double diff = std::fabs(ROS_TIME(&message) - queryTime);
                if (diff < bestWheelDiff)
                {
                    double candidateSigma = 0.0;
                    if (validForwardVelocity(
                            message.twist.twist.linear.x,
                            message.twist.covariance[0],
                            wheelMaxVelocityAbs,
                            candidateSigma,
                            wheelSigmaMin,
                            wheelSigmaMax))
                    {
                        bestWheelDiff = diff;
                        wheelVelocity = message.twist.twist.linear.x;
                        wheelSigma = candidateSigma;
                    }
                }
            }
            wheelValid = bestWheelDiff <= externalVelocityTimeout;
        }

        if (useStationaryVelocityConstraint &&
            ((radarValid && std::fabs(radarVelocity) <= stationaryVelocityThreshold) ||
             (wheelValid && std::fabs(wheelVelocity) <= stationaryVelocityThreshold)))
        {
            velocity = 0.0;
            sigma = stationaryVelocitySigma;
            haveLastExternalVelocity = true;
            lastExternalVelocity = velocity;
            return true;
        }

        double totalWeight = 0.0;
        double weightedVelocity = 0.0;
        if (radarValid)
        {
            const double weight = 1.0 / (radarSigma * radarSigma);
            totalWeight += weight;
            weightedVelocity += weight * radarVelocity;
        }
        if (wheelValid)
        {
            const double weight = 1.0 / (wheelSigma * wheelSigma);
            totalWeight += weight;
            weightedVelocity += weight * wheelVelocity;
        }

        if (totalWeight > 0.0)
        {
            velocity = weightedVelocity / totalWeight;
            sigma = std::sqrt(1.0 / totalWeight);
            haveLastExternalVelocity = true;
            lastExternalVelocity = velocity;
            return true;
        }

        if (allowFallback &&
            externalVelocityFallback == "hold" &&
            haveLastExternalVelocity)
        {
            velocity = lastExternalVelocity;
            sigma = std::max(radarSigmaMax, wheelSigmaMax);
            return true;
        }

        return false;
    }

    bool integrateExternalForwardDisplacement(
        double startTime,
        double endTime,
        double& displacement)
    {
        displacement = 0.0;
        if (endTime <= startTime)
            return false;

        vector<double> sampleTimes{startTime, endTime};
        for (const auto& message : radarQue)
        {
            const double stamp = ROS_TIME(&message);
            if (stamp > startTime && stamp < endTime)
                sampleTimes.push_back(stamp);
        }
        for (const auto& message : wheelOdomQue)
        {
            const double stamp = ROS_TIME(&message);
            if (stamp > startTime && stamp < endTime)
                sampleTimes.push_back(stamp);
        }
        std::sort(sampleTimes.begin(), sampleTimes.end());
        sampleTimes.erase(
            std::unique(sampleTimes.begin(), sampleTimes.end()),
            sampleTimes.end());

        double previousVelocity = 0.0;
        double unusedSigma = 0.0;
        if (!selectExternalForwardVelocity(
                sampleTimes.front(), previousVelocity, unusedSigma))
            return false;

        for (size_t i = 1; i < sampleTimes.size(); ++i)
        {
            double currentVelocity = 0.0;
            if (!selectExternalForwardVelocity(
                    sampleTimes[i], currentVelocity, unusedSigma))
                return false;

            const double dt = sampleTimes[i] - sampleTimes[i - 1];
            displacement += 0.5 * (previousVelocity + currentVelocity) * dt;
            previousVelocity = currentVelocity;
        }

        return std::isfinite(displacement);
    }

    bool applyExternalForwardMotion(
        double currentTime,
        gtsam::NavState& state)
    {
        if (!useExternalForwardMotion || lastGraphCorrectionTime < 0.0)
            return false;

        double externalVelocity = 0.0;
        double externalSigma = 0.0;
        double externalDisplacement = 0.0;
        if (!selectExternalForwardVelocity(
                currentTime, externalVelocity, externalSigma) ||
            !integrateExternalForwardDisplacement(
                lastGraphCorrectionTime,
                currentTime,
                externalDisplacement))
        {
            ROS_WARN_THROTTLE(
                5.0,
                "External forward motion unavailable; retaining IMU forward propagation.");
            return false;
        }

        const gtsam::Matrix33 currentRotation = state.pose().rotation().matrix();
        const gtsam::Vector3 currentForwardAxis = currentRotation.col(0);
        const gtsam::Vector3 imuVelocity = state.v();
        const gtsam::Vector3 hybridVelocity =
            imuVelocity +
            currentForwardAxis *
                (externalVelocity - currentForwardAxis.dot(imuVelocity));

        const gtsam::Vector3 anchorForwardAxis =
            prevStateOdom.pose().rotation().matrix().col(0);
        const gtsam::Point3 anchorPosition = prevStateOdom.position();
        const gtsam::Point3 imuPosition = state.position();
        const gtsam::Vector3 imuPositionDelta = imuPosition - anchorPosition;
        const gtsam::Point3 hybridPosition =
            imuPosition +
            anchorForwardAxis *
                (externalDisplacement -
                 anchorForwardAxis.dot(imuPositionDelta));

        state = gtsam::NavState(
            gtsam::Pose3(state.pose().rotation(), hybridPosition),
            hybridVelocity);

        ROS_DEBUG_THROTTLE(
            1.0,
            "External forward propagation: v=%.3f sigma=%.3f ds=%.3f",
            externalVelocity,
            externalSigma,
            externalDisplacement);
        return true;
    }

    void pruneVelocityBuffers(double currentCorrectionTime)
    {
        const double radarHistory = std::max(1.0, radarTimeSyncTolerance * 10.0);
        while (!radarQue.empty() && ROS_TIME(&radarQue.front()) < currentCorrectionTime - radarHistory)
            radarQue.pop_front();

        const double wheelHistory = std::max(1.0, wheelTimeSyncTolerance * 10.0);
        while (!wheelOdomQue.empty() && ROS_TIME(&wheelOdomQue.front()) < currentCorrectionTime - wheelHistory)
            wheelOdomQue.pop_front();
    }

    bool getClosestRadar(double currentCorrectionTime, geometry_msgs::TwistWithCovarianceStamped& radarMsg) const
    {
        if (radarQue.empty())
            return false;

        double bestDiff = std::numeric_limits<double>::max();
        int bestIndex = -1;
        for (int i = 0; i < (int)radarQue.size(); ++i)
        {
            double diff = std::fabs(ROS_TIME(&radarQue[i]) - currentCorrectionTime);
            if (diff < bestDiff)
            {
                bestDiff = diff;
                bestIndex = i;
            }
        }

        if (bestIndex < 0 || bestDiff > radarTimeSyncTolerance)
            return false;

        radarMsg = radarQue[bestIndex];
        return true;
    }

    bool getClosestWheelOdom(double currentCorrectionTime, nav_msgs::Odometry& wheelMsg) const
    {
        if (wheelOdomQue.empty())
            return false;

        double bestDiff = std::numeric_limits<double>::max();
        int bestIndex = -1;
        for (int i = 0; i < (int)wheelOdomQue.size(); ++i)
        {
            double diff = std::fabs(ROS_TIME(&wheelOdomQue[i]) - currentCorrectionTime);
            if (diff < bestDiff)
            {
                bestDiff = diff;
                bestIndex = i;
            }
        }

        if (bestIndex < 0 || bestDiff > wheelTimeSyncTolerance)
            return false;

        wheelMsg = wheelOdomQue[bestIndex];
        return true;
    }

    struct VelocityFactorDiagnostics
    {
        bool radarAdded = false;
        double radarVelocity = std::numeric_limits<double>::quiet_NaN();
        double radarSigma = std::numeric_limits<double>::quiet_NaN();
        bool wheelAdded = false;
        double wheelVelocity = std::numeric_limits<double>::quiet_NaN();
        double wheelSigma = std::numeric_limits<double>::quiet_NaN();
        bool consensusGaussian = false;
        bool recoveryGaussian = false;
        bool stationaryPriorAdded = false;
        bool externalDisplacementAdded = false;
        double externalDisplacement = std::numeric_limits<double>::quiet_NaN();
    };

    VelocityFactorDiagnostics addOptionalVelocityFactors(double currentCorrectionTime)
    {
        VelocityFactorDiagnostics diagnostics;
        pruneVelocityBuffers(currentCorrectionTime);

        geometry_msgs::TwistWithCovarianceStamped radarMsg;
        nav_msgs::Odometry wheelMsg;
        double radarSigma = 0.0;
        double wheelSigma = 0.0;
        const bool radarValid =
            useRadarFactor &&
            getClosestRadar(currentCorrectionTime, radarMsg) &&
            validForwardVelocity(radarMsg.twist.twist.linear.x,
                                 radarMsg.twist.covariance[0],
                                 radarMaxVelocityAbs,
                                 radarSigma,
                                 radarSigmaMin,
                                 radarSigmaMax);
        const bool wheelValid =
            useWheelFactor &&
            getClosestWheelOdom(currentCorrectionTime, wheelMsg) &&
            validForwardVelocity(wheelMsg.twist.twist.linear.x,
                                 wheelMsg.twist.covariance[0],
                                 wheelMaxVelocityAbs,
                                 wheelSigma,
                                 wheelSigmaMin,
                                 wheelSigmaMax);

        diagnostics.consensusGaussian =
            useVelocityConsensus &&
            radarValid &&
            wheelValid &&
            velocityAgreementThreshold >= 0.0 &&
            std::fabs(radarMsg.twist.twist.linear.x - wheelMsg.twist.twist.linear.x) <=
                velocityAgreementThreshold;

        const bool radarStationary =
            radarValid && std::fabs(radarMsg.twist.twist.linear.x) <= stationaryVelocityThreshold;
        const bool wheelStationary =
            wheelValid && std::fabs(wheelMsg.twist.twist.linear.x) <= stationaryVelocityThreshold;
        const bool anyVelocityValid = radarValid || wheelValid;
        const bool allValidVelocitiesAboveExit =
            anyVelocityValid &&
            (!radarValid ||
             std::fabs(radarMsg.twist.twist.linear.x) >= stationaryExitVelocityThreshold) &&
            (!wheelValid ||
             std::fabs(wheelMsg.twist.twist.linear.x) >= stationaryExitVelocityThreshold);

        if (useStationaryVelocityConstraint)
        {
            if (radarStationary || wheelStationary)
            {
                stationaryLatched = true;
                velocityRecoveryActive = false;
            }
            else if (stationaryLatched && allValidVelocitiesAboveExit)
            {
                stationaryLatched = false;
                velocityRecoveryActive = true;
                ROS_INFO("Leaving stationary mode; enabling Gaussian velocity recovery.");
            }
        }
        else
        {
            stationaryLatched = false;
            velocityRecoveryActive = false;
        }

        diagnostics.recoveryGaussian = velocityRecoveryActive;
        const bool useGaussianVelocityFactors =
            useExternalForwardMotion ||
            diagnostics.consensusGaussian ||
            diagnostics.recoveryGaussian;

        if (useRadarFactor)
        {
            if (radarValid)
            {
                auto baseNoise = gtsam::noiseModel::Isotropic::Sigma(1, radarSigma);
                gtsam::SharedNoiseModel factorNoise = baseNoise;
                if (!useGaussianVelocityFactors)
                    factorNoise = makeVelocityNoiseModel(baseNoise, radarVelocityLoss);
                graphFactors.add(boost::make_shared<lio_sam::RadarVelocityFactor>(
                    X(key), V(key), radarMsg.twist.twist.linear.x, body_R_radar, factorNoise));
                diagnostics.radarAdded = true;
                diagnostics.radarVelocity = radarMsg.twist.twist.linear.x;
                diagnostics.radarSigma = radarSigma;
                ROS_DEBUG_THROTTLE(5.0, "Added radar velocity factor: v=%.3f sigma=%.3f mode=%s",
                                   radarMsg.twist.twist.linear.x, radarSigma,
                                   diagnostics.recoveryGaussian ? "gaussian-recovery" :
                                   diagnostics.consensusGaussian ? "gaussian-consensus" :
                                   radarVelocityLoss.c_str());
            }
            else
            {
                ROS_DEBUG_THROTTLE(5.0, "Rejected radar velocity factor.");
            }
        }

        if (useWheelFactor)
        {
            if (wheelValid)
            {
                auto baseNoise = gtsam::noiseModel::Isotropic::Sigma(1, wheelSigma);
                gtsam::SharedNoiseModel factorNoise = baseNoise;
                if (!useGaussianVelocityFactors)
                    factorNoise = makeVelocityNoiseModel(baseNoise, wheelVelocityLoss);
                graphFactors.add(boost::make_shared<lio_sam::WheelVelocityFactor>(
                    X(key), V(key), wheelMsg.twist.twist.linear.x, factorNoise));
                diagnostics.wheelAdded = true;
                diagnostics.wheelVelocity = wheelMsg.twist.twist.linear.x;
                diagnostics.wheelSigma = wheelSigma;
                ROS_DEBUG_THROTTLE(5.0, "Added wheel velocity factor: v=%.3f sigma=%.3f mode=%s",
                                   wheelMsg.twist.twist.linear.x, wheelSigma,
                                   diagnostics.recoveryGaussian ? "gaussian-recovery" :
                                   diagnostics.consensusGaussian ? "gaussian-consensus" :
                                   wheelVelocityLoss.c_str());
            }
            else
            {
                ROS_DEBUG_THROTTLE(5.0, "Rejected wheel velocity factor.");
            }
        }

        if (useNonholonomicFactor && nonholonomicSigma > 0.0 && std::isfinite(nonholonomicSigma))
        {
            auto noise = gtsam::noiseModel::Isotropic::Sigma(2, nonholonomicSigma);
            graphFactors.add(boost::make_shared<lio_sam::NonholonomicVelocityFactor>(X(key), V(key), noise));
            ROS_DEBUG_THROTTLE(5.0, "Added nonholonomic velocity factor: sigma=%.3f", nonholonomicSigma);
        }

        if (useStationaryVelocityConstraint &&
            stationaryVelocityThreshold >= 0.0 &&
            stationaryExitVelocityThreshold > stationaryVelocityThreshold &&
            stationaryVelocitySigma > 0.0 &&
            std::isfinite(stationaryVelocitySigma) &&
            stationaryLatched &&
            anyVelocityValid)
        {
            auto stationaryNoise = gtsam::noiseModel::Isotropic::Sigma(3, stationaryVelocitySigma);
            graphFactors.add(gtsam::PriorFactor<gtsam::Vector3>(
                V(key), gtsam::Vector3::Zero(), stationaryNoise));
            diagnostics.stationaryPriorAdded = true;
            ROS_DEBUG_THROTTLE(1.0,
                               "Added zero-velocity prior: radar_stationary=%s wheel_stationary=%s sigma=%.3f",
                               radarStationary ? "true" : "false",
                               wheelStationary ? "true" : "false",
                               stationaryVelocitySigma);
        }

        return diagnostics;
    }

    void odometryHandler(const nav_msgs::Odometry::ConstPtr& odomMsg)
    {
        std::lock_guard<std::mutex> lock(mtx);

        double currentCorrectionTime = ROS_TIME(odomMsg);

        // make sure we have imu data to integrate
        if (imuQueOpt.empty())
            return;

        float p_x = odomMsg->pose.pose.position.x;
        float p_y = odomMsg->pose.pose.position.y;
        float p_z = odomMsg->pose.pose.position.z;
        float r_x = odomMsg->pose.pose.orientation.x;
        float r_y = odomMsg->pose.pose.orientation.y;
        float r_z = odomMsg->pose.pose.orientation.z;
        float r_w = odomMsg->pose.pose.orientation.w;
        bool degenerate = (int)odomMsg->pose.covariance[0] == 1 ? true : false;
        gtsam::Pose3 lidarPose = gtsam::Pose3(gtsam::Rot3::Quaternion(r_w, r_x, r_y, r_z), gtsam::Point3(p_x, p_y, p_z));


        // 0. initialize system
        if (systemInitialized == false)
        {
            resetOptimization();

            // pop old IMU message
            while (!imuQueOpt.empty())
            {
                if (ROS_TIME(&imuQueOpt.front()) < currentCorrectionTime - delta_t)
                {
                    lastImuT_opt = ROS_TIME(&imuQueOpt.front());
                    imuQueOpt.pop_front();
                }
                else
                    break;
            }
            // initial pose
            prevPose_ = lidarPose.compose(lidar2Imu);
            gtsam::PriorFactor<gtsam::Pose3> priorPose(X(0), prevPose_, priorPoseNoise);
            graphFactors.add(priorPose);
            // initial velocity
            prevVel_ = gtsam::Vector3(0, 0, 0);
            prevState_ = gtsam::NavState(prevPose_, prevVel_);
            gtsam::PriorFactor<gtsam::Vector3> priorVel(V(0), prevVel_, priorVelNoise);
            graphFactors.add(priorVel);
            // initial bias
            prevBias_ = gtsam::imuBias::ConstantBias();
            gtsam::PriorFactor<gtsam::imuBias::ConstantBias> priorBias(B(0), prevBias_, priorBiasNoise);
            graphFactors.add(priorBias);
            // add values
            graphValues.insert(X(0), prevPose_);
            graphValues.insert(V(0), prevVel_);
            graphValues.insert(B(0), prevBias_);
            // optimize once
            optimizer.update(graphFactors, graphValues);
            graphFactors.resize(0);
            graphValues.clear();

            imuIntegratorImu_->resetIntegrationAndSetBias(prevBias_);
            imuIntegratorOpt_->resetIntegrationAndSetBias(prevBias_);
            
            key = 1;
            lastGraphCorrectionTime = currentCorrectionTime;
            systemInitialized = true;
            return;
        }


        // reset graph for speed
        if (key == 100)
        {
            // get updated noise before reset
            gtsam::noiseModel::Gaussian::shared_ptr updatedPoseNoise = gtsam::noiseModel::Gaussian::Covariance(optimizer.marginalCovariance(X(key-1)));
            gtsam::noiseModel::Gaussian::shared_ptr updatedVelNoise  = gtsam::noiseModel::Gaussian::Covariance(optimizer.marginalCovariance(V(key-1)));
            gtsam::noiseModel::Gaussian::shared_ptr updatedBiasNoise = gtsam::noiseModel::Gaussian::Covariance(optimizer.marginalCovariance(B(key-1)));
            // reset graph
            resetOptimization();
            // add pose
            gtsam::PriorFactor<gtsam::Pose3> priorPose(X(0), prevPose_, updatedPoseNoise);
            graphFactors.add(priorPose);
            // add velocity
            gtsam::PriorFactor<gtsam::Vector3> priorVel(V(0), prevVel_, updatedVelNoise);
            graphFactors.add(priorVel);
            // add bias
            gtsam::PriorFactor<gtsam::imuBias::ConstantBias> priorBias(B(0), prevBias_, updatedBiasNoise);
            graphFactors.add(priorBias);
            // add values
            graphValues.insert(X(0), prevPose_);
            graphValues.insert(V(0), prevVel_);
            graphValues.insert(B(0), prevBias_);
            // optimize once
            optimizer.update(graphFactors, graphValues);
            graphFactors.resize(0);
            graphValues.clear();

            key = 1;
        }


        // 1. integrate imu data and optimize
        while (!imuQueOpt.empty())
        {
            // pop and integrate imu data that is between two optimizations
            sensor_msgs::Imu *thisImu = &imuQueOpt.front();
            double imuTime = ROS_TIME(thisImu);
            if (imuTime < currentCorrectionTime - delta_t)
            {
                double dt = (lastImuT_opt < 0) ? (1.0 / 500.0) : (imuTime - lastImuT_opt);
                imuIntegratorOpt_->integrateMeasurement(
                        gtsam::Vector3(thisImu->linear_acceleration.x, thisImu->linear_acceleration.y, thisImu->linear_acceleration.z),
                        gtsam::Vector3(thisImu->angular_velocity.x,    thisImu->angular_velocity.y,    thisImu->angular_velocity.z), dt);
                
                lastImuT_opt = imuTime;
                imuQueOpt.pop_front();
            }
            else
                break;
        }
        // add imu factor to graph
        const gtsam::PreintegratedImuMeasurements& preint_imu = dynamic_cast<const gtsam::PreintegratedImuMeasurements&>(*imuIntegratorOpt_);
        gtsam::ImuFactor imu_factor(X(key - 1), V(key - 1), X(key), V(key), B(key - 1), preint_imu);
        graphFactors.add(imu_factor);
        // add imu bias between factor
        graphFactors.add(gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>(B(key - 1), B(key), gtsam::imuBias::ConstantBias(),
                         gtsam::noiseModel::Diagonal::Sigmas(sqrt(imuIntegratorOpt_->deltaTij()) * noiseModelBetweenBias)));
        // add pose factor
        gtsam::Pose3 curPose = lidarPose.compose(lidar2Imu);
        gtsam::PriorFactor<gtsam::Pose3> pose_factor(X(key), curPose, degenerate ? correctionNoise2 : correctionNoise);
        graphFactors.add(pose_factor);
        VelocityFactorDiagnostics velocityDiagnostics =
            addOptionalVelocityFactors(currentCorrectionTime);
        if (useExternalForwardMotion && lastGraphCorrectionTime >= 0.0)
        {
            double externalDisplacement = 0.0;
            if (integrateExternalForwardDisplacement(
                    lastGraphCorrectionTime,
                    currentCorrectionTime,
                    externalDisplacement))
            {
                auto displacementNoise =
                    gtsam::noiseModel::Isotropic::Sigma(
                        1, externalDisplacementSigma);
                graphFactors.add(
                    boost::make_shared<lio_sam::LongitudinalDisplacementFactor>(
                        X(key - 1),
                        X(key),
                        externalDisplacement,
                        displacementNoise));
                velocityDiagnostics.externalDisplacementAdded = true;
                velocityDiagnostics.externalDisplacement = externalDisplacement;
                ROS_DEBUG_THROTTLE(
                    1.0,
                    "Added external longitudinal displacement factor: ds=%.3f sigma=%.3f",
                    externalDisplacement,
                    externalDisplacementSigma);
            }
            else
            {
                ROS_WARN_THROTTLE(
                    5.0,
                    "External longitudinal displacement unavailable; using IMU fallback for this interval.");
            }
        }
        // insert predicted values
        const double previousForwardVelocity =
            prevPose_.rotation().unrotate(prevVel_).x();
        gtsam::NavState propState_ = imuIntegratorOpt_->predict(prevState_, prevBias_);
        const double predictedForwardVelocity =
            propState_.pose().rotation().unrotate(propState_.v()).x();
        const double predictedForwardDelta =
            predictedForwardVelocity - previousForwardVelocity;
        const double preintegratedDeltaVelocityX = preint_imu.deltaVij().x();
        const double preintegrationDeltaTime = preint_imu.deltaTij();
        graphValues.insert(X(key), propState_.pose());
        graphValues.insert(V(key), propState_.v());
        graphValues.insert(B(key), prevBias_);
        // optimize
        optimizer.update(graphFactors, graphValues);
        optimizer.update();
        graphFactors.resize(0);
        graphValues.clear();
        // Overwrite the beginning of the preintegration for the next step.
        gtsam::Values result = optimizer.calculateEstimate();
        prevPose_  = result.at<gtsam::Pose3>(X(key));
        prevVel_   = result.at<gtsam::Vector3>(V(key));
        prevState_ = gtsam::NavState(prevPose_, prevVel_);
        prevBias_  = result.at<gtsam::imuBias::ConstantBias>(B(key));
        const double optimizedForwardVelocity =
            prevPose_.rotation().unrotate(prevVel_).x();
        ROS_INFO_THROTTLE(
            1.0,
            "Velocity optimization: predicted_body_x=%.3f optimized_body_x=%.3f "
            "predicted_delta_body_x=%.3f imu_delta_v_x=%.3f imu_dt=%.3f bias_accel_x=%.5f "
            "consensus_gaussian=%s recovery_gaussian=%s stationary_prior=%s "
            "external_displacement_added=%s external_ds=%.3f "
            "radar_added=%s radar_v=%.3f radar_sigma=%.3f "
            "wheel_added=%s wheel_v=%.3f wheel_sigma=%.3f",
            predictedForwardVelocity,
            optimizedForwardVelocity,
            predictedForwardDelta,
            preintegratedDeltaVelocityX,
            preintegrationDeltaTime,
            prevBias_.accelerometer().x(),
            velocityDiagnostics.consensusGaussian ? "true" : "false",
            velocityDiagnostics.recoveryGaussian ? "true" : "false",
            velocityDiagnostics.stationaryPriorAdded ? "true" : "false",
            velocityDiagnostics.externalDisplacementAdded ? "true" : "false",
            velocityDiagnostics.externalDisplacement,
            velocityDiagnostics.radarAdded ? "true" : "false",
            velocityDiagnostics.radarVelocity,
            velocityDiagnostics.radarSigma,
            velocityDiagnostics.wheelAdded ? "true" : "false",
            velocityDiagnostics.wheelVelocity,
            velocityDiagnostics.wheelSigma);
        // Reset the optimization preintegration object.
        imuIntegratorOpt_->resetIntegrationAndSetBias(prevBias_);
        // check optimization
        if (failureDetection(prevVel_, prevBias_))
        {
            resetParams();
            return;
        }
        lastGraphCorrectionTime = currentCorrectionTime;


        // 2. after optiization, re-propagate imu odometry preintegration
        prevStateOdom = prevState_;
        prevBiasOdom  = prevBias_;
        // first pop imu message older than current correction data
        double lastImuQT = -1;
        while (!imuQueImu.empty() && ROS_TIME(&imuQueImu.front()) < currentCorrectionTime - delta_t)
        {
            lastImuQT = ROS_TIME(&imuQueImu.front());
            imuQueImu.pop_front();
        }
        // repropogate
        if (!imuQueImu.empty())
        {
            // reset bias use the newly optimized bias
            imuIntegratorImu_->resetIntegrationAndSetBias(prevBiasOdom);
            // integrate imu message from the beginning of this optimization
            for (int i = 0; i < (int)imuQueImu.size(); ++i)
            {
                sensor_msgs::Imu *thisImu = &imuQueImu[i];
                double imuTime = ROS_TIME(thisImu);
                double dt = (lastImuQT < 0) ? (1.0 / 500.0) :(imuTime - lastImuQT);

                imuIntegratorImu_->integrateMeasurement(gtsam::Vector3(thisImu->linear_acceleration.x, thisImu->linear_acceleration.y, thisImu->linear_acceleration.z),
                                                        gtsam::Vector3(thisImu->angular_velocity.x,    thisImu->angular_velocity.y,    thisImu->angular_velocity.z), dt);
                lastImuQT = imuTime;
            }
        }

        ++key;
        doneFirstOpt = true;
    }

    bool failureDetection(const gtsam::Vector3& velCur, const gtsam::imuBias::ConstantBias& biasCur)
    {
        Eigen::Vector3f vel(velCur.x(), velCur.y(), velCur.z());
        if (vel.norm() > 30)
        {
            ROS_WARN("Large velocity, reset IMU-preintegration!");
            return true;
        }

        Eigen::Vector3f ba(biasCur.accelerometer().x(), biasCur.accelerometer().y(), biasCur.accelerometer().z());
        Eigen::Vector3f bg(biasCur.gyroscope().x(), biasCur.gyroscope().y(), biasCur.gyroscope().z());
        if (ba.norm() > 1.0 || bg.norm() > 1.0)
        {
            ROS_WARN("Large bias, reset IMU-preintegration!");
            return true;
        }

        return false;
    }

    void imuHandler(const sensor_msgs::Imu::ConstPtr& imu_raw)
    {
        std::lock_guard<std::mutex> lock(mtx);

        sensor_msgs::Imu thisImu = imuConverter(*imu_raw);

        imuQueOpt.push_back(thisImu);
        imuQueImu.push_back(thisImu);

        if (doneFirstOpt == false)
            return;

        double imuTime = ROS_TIME(&thisImu);
        double dt = (lastImuT_imu < 0) ? (1.0 / 500.0) : (imuTime - lastImuT_imu);
        lastImuT_imu = imuTime;

        // integrate this single imu message
        imuIntegratorImu_->integrateMeasurement(gtsam::Vector3(thisImu.linear_acceleration.x, thisImu.linear_acceleration.y, thisImu.linear_acceleration.z),
                                                gtsam::Vector3(thisImu.angular_velocity.x,    thisImu.angular_velocity.y,    thisImu.angular_velocity.z), dt);

        // predict odometry
        gtsam::NavState currentState = imuIntegratorImu_->predict(prevStateOdom, prevBiasOdom);
        applyExternalForwardMotion(imuTime, currentState);

        // publish odometry
        nav_msgs::Odometry odometry;
        odometry.header.stamp = thisImu.header.stamp;
        odometry.header.frame_id = odometryFrame;
        odometry.child_frame_id = "odom_imu";

        // transform imu pose to ldiar
        gtsam::Pose3 imuPose = gtsam::Pose3(currentState.quaternion(), currentState.position());
        gtsam::Pose3 lidarPose = imuPose.compose(imu2Lidar);

        odometry.pose.pose.position.x = lidarPose.translation().x();
        odometry.pose.pose.position.y = lidarPose.translation().y();
        odometry.pose.pose.position.z = lidarPose.translation().z();
        odometry.pose.pose.orientation.x = lidarPose.rotation().toQuaternion().x();
        odometry.pose.pose.orientation.y = lidarPose.rotation().toQuaternion().y();
        odometry.pose.pose.orientation.z = lidarPose.rotation().toQuaternion().z();
        odometry.pose.pose.orientation.w = lidarPose.rotation().toQuaternion().w();
        
        odometry.twist.twist.linear.x = currentState.velocity().x();
        odometry.twist.twist.linear.y = currentState.velocity().y();
        odometry.twist.twist.linear.z = currentState.velocity().z();
        odometry.twist.twist.angular.x = thisImu.angular_velocity.x + prevBiasOdom.gyroscope().x();
        odometry.twist.twist.angular.y = thisImu.angular_velocity.y + prevBiasOdom.gyroscope().y();
        odometry.twist.twist.angular.z = thisImu.angular_velocity.z + prevBiasOdom.gyroscope().z();
        pubImuOdometry.publish(odometry);
    }

    void radarHandler(const geometry_msgs::TwistWithCovarianceStamped::ConstPtr& radarMsg)
    {
        std::lock_guard<std::mutex> lock(mtx);

        radarQue.push_back(*radarMsg);
        while (radarQue.size() > velocityBufferSize)
            radarQue.pop_front();
    }

    void wheelOdomHandler(const nav_msgs::Odometry::ConstPtr& wheelMsg)
    {
        std::lock_guard<std::mutex> lock(mtx);

        wheelOdomQue.push_back(*wheelMsg);
        while (wheelOdomQue.size() > velocityBufferSize)
            wheelOdomQue.pop_front();
    }
};


int main(int argc, char** argv)
{
    ros::init(argc, argv, "roboat_loam");
    
    IMUPreintegration ImuP;

    TransformFusion TF;

    ROS_INFO("\033[1;32m----> IMU Preintegration Started.\033[0m");
    
    ros::MultiThreadedSpinner spinner(4);
    spinner.spin();
    
    return 0;
}
