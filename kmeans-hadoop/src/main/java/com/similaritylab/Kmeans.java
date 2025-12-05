package com.similaritylab;
import java.net.URI;
import java.util.ArrayList;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.KeyValueTextInputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import java.io.IOException;
import java.io.FileReader;
import java.io.BufferedReader;
import java.io.File;
import java.lang.Math;
import java.util.Arrays;
import java.util.List;

public class Kmeans {

    private static String data;
    private static String centroid;
    private static String output;
    private static String norm;
    private static String input_k;
    private static String input_n;

    public static class MyMapper extends Mapper<LongWritable, Text, Text, Text> {

        ArrayList<String[]> centroids = new ArrayList<>();

        @Override
        protected void setup(Mapper<LongWritable, Text, Text, Text>.Context context)
                throws IOException, InterruptedException {

            URI[] files =  context.getCacheFiles();

            if (files != null && files.length > 0) {

                BufferedReader reader = new BufferedReader(new FileReader(new File(files[0])));
                String line_single;
                while ((line_single = reader.readLine()) != null) {
                    String[] l = line_single.split(",");
                    centroids.add(l);
                }
            }
            super.setup(context);
        }

        public Double Euclidean(String[] p, String[] c) {
            double sum = 0;

            for (int i = 0; i < p.length; i++) {
                double point = Float.parseFloat(p[i]);
                double centroid = Float.parseFloat(c[i]);
                double diff = Math.pow(Math.abs(point - centroid), 2);
                sum += diff;
            }
            return Math.sqrt(sum);
        }

        public Double Taxicab(String[] p, String[] c) {
            double sum = 0;

            for (int i = 0; i < p.length; i++) {
                double point = Float.parseFloat(p[i]);
                double centroid = Float.parseFloat(c[i]);
                double diff = Math.abs(point - centroid);
                sum += diff;
            }
            return sum;
        }

        public Double EuclideanNorm(String[] p) {
            double sum = 0;

            for (int i = 0; i < p.length; i++) {
                double point = Float.parseFloat(p[i]);
                double diff = Math.pow(Math.abs(point), 2);
                sum += diff;
            }
            return Math.sqrt(sum);
        }

        public void map(LongWritable key, Text text, Mapper.Context context)
                throws IOException, InterruptedException  {
            String record = text.toString();
            String[] row_record = record.split(",");
            String[] new_centroid = centroids.get(0);
            double new_dist = Double.POSITIVE_INFINITY;
            for (int i = 0; i < centroids.size(); i++){
                double dist = 0;
                if (norm.equals("1")){
                    dist = Taxicab(row_record, centroids.get(i));
                }
                else if (norm.equals("2")){
                    dist = Euclidean(row_record, centroids.get(i));
                }

                if (dist <= new_dist){
                    if (dist == new_dist){
                        if (EuclideanNorm(centroids.get(i)) < EuclideanNorm(new_centroid)){
                            new_centroid = centroids.get(i);
                            new_dist = dist;
                        }
                    }
                    else {
                        new_centroid = centroids.get(i);
                        new_dist = dist;
                    }
                }
            }
//            new_dist = Math.pow(new_dist, 2);
            record = Double.toString(new_dist).concat(",").concat(record);
            String result = String.join(",", new_centroid);
            context.write(new Text(result), new Text(record));
        }

    }

    public static class MyReducer extends Reducer<Text, Text, Text, Text> {

        public void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException  {

            double cost = 0;
            ArrayList<String[]> grid = new ArrayList<>();
            for (Text point: values){
                String line = point.toString();
                List<String> out = Arrays.asList(line.split(",", 2));
                String[] points = out.get(1).split(",");
                cost += Double.parseDouble(out.get(0));
                grid.add(points);
            }
//            System.out.println(cost);

            double sum = 0;
            int count = 0;
            ArrayList<String> coor = new ArrayList<>();
            for (int i = 0; i < grid.get(0).length; i++){
                sum = 0;
                count = 0;
                for (int j = 0; j < grid.size(); j++){
                    sum += Double.parseDouble(grid.get(j)[i]);
                    count += 1;
                }
                coor.add(Double.toString(sum/count));
            }
            String output_key = coor.get(0);
            ArrayList<String> output_val = new ArrayList<>();
            for (int i = 1; i < coor.size(); i++){
                output_val.add(coor.get(i));
            }
            String val = String.join(",", output_val);
            context.write(new Text(output_key), new Text(val));
        }
    }

    public static void main(String[] args) throws
            IOException, ClassNotFoundException, InterruptedException {
        for(int i = 0; i < args.length; ++i) {
            if (args[i].equals("--inputPath")) {
                data = args[++i];
            } else if (args[i].equals("--centroidPath")){
                centroid = args[++i];
            } else if (args[i].equals("--norm")){
                norm = args[++i];
            } else if (args[i].equals("-k")) {
                input_k = args[++i];
            } else if (args[i].equals("-n")) {
                input_n = args[++i];
            } else if (args[i].equals("--outputScheme")) {
                output = args[++i];
            }
        }

        Configuration conf = new Configuration();
        conf.set("mapred.textoutputformat.separator", ",");
        conf.set("mapreduce.job.queuename", "default");

        Job KmeansJob = Job.getInstance(conf, "KmeansJob");

        // required for this to work on flux
        KmeansJob.setJarByClass(Kmeans.class);

        KmeansJob.setMapperClass(MyMapper.class);
        KmeansJob.setReducerClass(MyReducer.class);

        KmeansJob.setMapOutputKeyClass(Text.class);
        KmeansJob.setMapOutputValueClass(Text.class);

        KmeansJob.setOutputKeyClass(Text.class);
        KmeansJob.setOutputValueClass(Text.class);

        KmeansJob.setInputFormatClass(TextInputFormat.class);
        KmeansJob.setOutputFormatClass(TextOutputFormat.class);
        KmeansJob.addCacheFile(new File(centroid).toURI());

        FileInputFormat.addInputPath(KmeansJob, new Path(data));
        FileOutputFormat.setOutputPath(KmeansJob, new Path(output+"1"));

        KmeansJob.waitForCompletion(true);

        for (int i = 1; i < Integer.parseInt(input_n); i++){
            Job KmeansJob2 = Job.getInstance(conf, "KmeansJob2");

            KmeansJob2.setJarByClass(Kmeans.class);

            KmeansJob2.setMapperClass(MyMapper.class);
            KmeansJob2.setReducerClass(MyReducer.class);
            KmeansJob2.addCacheFile(new File(output+i+"/part-r-00000").toURI());
            int cur_i = i+1;

            KmeansJob2.setMapOutputKeyClass(Text.class);
            KmeansJob2.setMapOutputValueClass(Text.class);

            KmeansJob2.setOutputKeyClass(Text.class);
            KmeansJob2.setOutputValueClass(Text.class);

            KmeansJob2.setInputFormatClass(TextInputFormat.class);
            KmeansJob2.setOutputFormatClass(TextOutputFormat.class);

            FileInputFormat.addInputPath(KmeansJob2, new Path(data));
            FileOutputFormat.setOutputPath(KmeansJob2, new Path(output + cur_i));

            KmeansJob2.waitForCompletion(true);

        }

    }

}
